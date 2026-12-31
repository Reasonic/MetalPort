"""m4Checks: cheaper checks of 2 to 16 drafted tokens for Q4_K on Macs without a GPU matrix unit. NOT bit-exact, fast mode only.

Stock's few-row kernel turns every Q4_K weight into FP32 with its scale and minimum and multiplies that. Here the matrix products
take the 4-bit code itself, minus 8, as FP16. The scale is applied to the sum of 32 or 64 columns, and the rest of the minimum through
the sum of the inputs of these columns. Weights stay exact, only the order of the additions and roundings changes.
  two   a scale for every 32 weights, for any Q4_K file
  one   a scale for every 64, for files in which all groups of a block share scale and minimum, such as the published Muse file
  fp16  the same with the inputs as FP16
Only "one" is built into fast mode, and only with MP_M2_UNIT=1. MP_M2_NO=CHECKS turns it off.

Measured on an M4 Max with 32 GPU cores and macOS 26.5, 8 rows, stock against "one":
  6656 x 19968   0.36 -> 0.25 ms
  19968 x 6656   0.43 -> 0.26 ms
  6656 x 4096    0.06 -> 0.05 ms       16 rows gain 6 to 15%
  Muse checks 8 tokens in 56 ms instead of 75, and fast mode writes code, JSON and a story with 61, 67 and 62 tokens/s, before 40, 49 and 44.
Scores of 4,096 tokens read 8 at a time, against stock reading them at once: perplexity -0.002% +- 0.005 (docs)
and +0.004% +- 0.005 (code), the same best token for 100% and 99.95%.
Early loads, whole ranges of columns for each SIMD group, 4 or 16 groups and 64 rows were not faster. Reading the weights is the limit.
"two" is no faster than stock for most shapes.
usage: python -m validation.gguf.build_t_m4_checks METAL_SRC FOLDER   writes FOLDER/checks.metal for t_muse_rows.mm
"""
import sys
from pathlib import Path

from . import build_t_m2_decode as one_token
from . import build_t_muse as muse
from .build_moe import replace_once
from .build_t_muse_rows import AUTO, BASE, DEVICE, FUNCTION, KERNELS as FEW

KERNELS = r"""
// Lane (fm, fn) of a simdgroup holds the codes of weight row fm: bytes 8*(fn/2) .. +7 of the 32 bytes of 64 columns.
// Step s of the first four multiplies columns 4*j + s (low halves of the bytes), step s of the last four columns 32 + 4*j + s.
template<short NT, short RT, bool ONE, typename IN, typename IN4>
kernel void kernel_mp_rows_q4_K(
        constant ggml_metal_kargs_mul_mv_ext & args, device const char * src0, device const char * src1, device char * dst, device const char * src2,
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);
    device const block_q4_K * w[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) w[t] = (device const block_q4_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    device const float4 * x[RT][2];
    FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) x[r][e] = (device const float4 *) mul_mv_mma_src1_row(tile, args, src1, r, e) + tile.fm;
    float acc[RT][NT][2] = {};
    const int chunks = args.ne00/64;
    for (int g = sgitg; g < chunks; g += NSG) {
        const short p = g%4;
        simdgroup_matrix<IN, 8, 8> in[RT][8];
        float2 sums[RT][2];         // of the inputs of 32 columns, for the two tokens of this lane
        FOR_UNROLL (short r = 0; r < RT; ++r) {
            float4 v[2][2];
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                FOR_UNROLL (short e = 0; e < 2; ++e) v[h][e] = x[r][e][16*g + 8*h];
                FOR_UNROLL (short s = 0; s < 4; ++s) FOR_UNROLL (short e = 0; e < 2; ++e) in[r][4*h + s].thread_elements()[e] = IN(v[h][e][s]);
                sums[r][h] = float2(dot(v[h][0], float4(1)), dot(v[h][1], float4(1)));
            }
            if (ONE) sums[r][0] += sums[r][1];
            FOR_UNROLL (short h = 0; h < (ONE ? 1 : 2); ++h) {
                sums[r][h] += simd_shuffle_xor(sums[r][h], 2);
                sums[r][h] += simd_shuffle_xor(sums[r][h], 4);
                sums[r][h] += simd_shuffle_xor(sums[r][h], 16);
            }
        }
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const block_q4_K & from = w[t][g/4];
            const uint2 q = *(device const uint2 *)(from.qs + 32*p + 4*tile.fn);
            const float2 whole = float2(from.d, from.dmin);
            simdgroup_float8x8 sum[RT];
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                if (h == 0 || !ONE) FOR_UNROLL (short r = 0; r < RT; ++r) sum[r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                const uint2 part = (h ? q >> 4 : q) & 0x0f0f0f0fu;
                const half4 a = half4(as_type<uchar4>(part.x)) - 8, b = half4(as_type<uchar4>(part.y)) - 8;
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 code;
                    code.thread_elements()[0] = a[s];
                    code.thread_elements()[1] = b[s];
                    FOR_UNROLL (short r = 0; r < RT; ++r) simdgroup_multiply_accumulate(sum[r], code, in[r][4*h + s], sum[r]);
                }
                if (ONE && h == 0) continue;
                const float2 scale = whole*float2(ONE ? uchar2(from.scales[0] & 63, from.scales[4] & 63) : get_scale_min_k4_just2(2*p, h, from.scales));
                const float rest = 8*scale.x - scale.y;
                FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e)
                    acc[r][t][e] = fma(scale.x, sum[r].thread_elements()[e], fma(rest, sums[r][ONE ? 0 : h][e], acc[r][t][e]));
            }
        }
    }
    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}
@NAMES@
"""
NAME = 'template [[host_name("kernel_mp_rows_q4_K_%s_nt%d_rt%d")]] kernel mul_mv_mma_t kernel_mp_rows_q4_K<%d, %d, %s, %s, %s>;'
KINDS = {"two": ("false", "float", "float4"), "one": ("true", "float", "float4"), "fp16": ("true", "half", "half4")}


def kernels(kinds=KINDS):
    return KERNELS.replace("@NAMES@", "\n".join(NAME % (kind, nt, rt, nt, rt, *KINDS[kind]) for kind in kinds for nt in (1, 2, 4) for rt in (1, 2)))

CODE = r"""
static bool mp_checks_on(ggml_metal_library_t lib, const ggml_tensor * op) {
    const auto dev = ggml_metal_library_get_device(lib);
    const char * unit = std::getenv("MP_M2_UNIT");
    return op->src[0]->type == GGML_TYPE_Q4_K && op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[0] % 256 == 0 &&
        !ggml_metal_device_get_props(dev)->has_tensor && unit && !std::strcmp(unit, "1") && mp_m2_part(dev, "CHECKS") && mp_muse_uniform(op->src[0]);
}
"""
INCLUDES = "".join(f"#include {name}\n" for name in ("<atomic>", "<cstdlib>", "<cstring>", "<map>", "<mutex>", "<thread>", "<vector>", '"ggml-backend-impl.h"'))


def checks(src):
    """Works on any source set of fast mode that has the two files. Only with MP_M2_UNIT=1, also on an M2, where nobody timed it."""
    text = muse.HOST_CODE
    first = text.index("static bool mp_muse_even(")
    even = text[first:text.index("\n}\n", text.index("static bool mp_muse_uniform(")) + 3]
    device = replace_once(src[DEVICE].replace(one_token.PART, ""), FUNCTION, one_token.PART + even + CODE + FUNCTION)
    device = replace_once(device, AUTO, AUTO + "    if (op->src[0]->ne[0] > 8192 && tiling.nt == 4 && mp_checks_on(lib, op)) tiling.nt = 2;     // fastest for 19,968 columns\n")
    device = replace_once(device, BASE, BASE + '    if (mp_checks_on(lib, op)) snprintf(base, 256, "kernel_mp_rows_q4_K_one_nt%d_rt%d", nt, rt);\n')
    return {**src, DEVICE: INCLUDES + device, FEW: src[FEW] + kernels(("one",))}


def write(src, out):
    """One shader text with stock's kernels for few rows and these."""
    from .t_muse_kernel import join
    src, out = Path(src), Path(out)
    files = {FEW: (src / FEW).read_text() + kernels()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "checks.metal").write_text(join(FEW, files, src, {FEW}))


if __name__ == "__main__":
    write(*sys.argv[1:])
