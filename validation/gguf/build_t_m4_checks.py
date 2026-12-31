"""m4Checks: cheaper checks of 2 to 16 drafted tokens for Q4_K on Macs without a GPU matrix unit. NOT bit-exact, fast mode only.

Stock's few-row kernel turns every Q4_K weight into FP32 with its scale and minimum and multiplies that. Here the matrix products
take the 4-bit code itself. With 8 tokens the arithmetic is the limit, not the memory (without any reads a product takes nearly as long),
and unpacking is a large part of it. So two codes at a time become FP16 numbers with a shift, an AND and an OR: their bits are the upper
bits of the fraction of 8 + code/2. The scale is applied to the sum of 128 columns, for more than 8 rows of 64, and the 8 and the minimum
through the sum of the inputs of these columns. Weights stay exact, only the order of the additions and roundings changes.
For files in which all groups of a block share scale and minimum, such as the published Muse file.
Built into fast mode, only with MP_M2_UNIT=1. MP_M2_NO=CHECKS turns it off.

Measured on an M4 Max with 32 GPU cores and macOS 26.5, 8 rows, ms for stock, the first version (codes minus 8 by conversion, a scale for
every 64 columns), this one, and this one without unpacking (wrong results, the floor of this design):
  6656 x 19968   0.36    0.253   0.240   0.23
  19968 x 6656   0.43    0.265   0.242   0.23
  6656 x 4096    0.071   0.057   0.054   0.05
FP16 inputs, or half of the SIMD groups in FP16, gained at most 0.004 ms. 256 columns with one scale were slower.
Early loads, 4 or 16 groups and 64 rows were not faster either.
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
// Matrix a of step s multiplies columns 4*j + s (low halves of the bytes), matrix b columns 32 + 4*j + s.
// SPAN chunks of 64 columns share a scale and stay in one SIMD group.
template<short NT, short RT, short SPAN>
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
    const int spans = args.ne00/(64*SPAN);
    for (int g = sgitg; g < spans; g += NSG) {
        simdgroup_float8x8 sum[NT][RT];
        float2 sums[RT];
        FOR_UNROLL (short r = 0; r < RT; ++r) { sums[r] = 0; FOR_UNROLL (short t = 0; t < NT; ++t) sum[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f); }
        FOR_UNROLL (short c = 0; c < SPAN; ++c) {
            const int at = g*SPAN + c;
            simdgroup_float8x8 in[RT][8];
            FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short h = 0; h < 2; ++h) FOR_UNROLL (short e = 0; e < 2; ++e) {
                const float4 v = x[r][e][16*at + 8*h];
                FOR_UNROLL (short s = 0; s < 4; ++s) in[r][4*h + s].thread_elements()[e] = v[s];
                sums[r][e] += dot(v, float4(1));
            }
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const ushort4 q = *(device const ushort4 *)(w[t][at/4].qs + 32*(at%4) + 4*tile.fn);
                // Two codes at once: their four bits become the upper bits of an FP16 fraction, which gives 8 + code/2.
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    const uint two = as_type<uint>(s < 2 ? q.xz : q.yw);
                    const uint low = s%2 ? two >> 2 : two << 6, high = s%2 ? two >> 6 : two << 2;
                    simdgroup_half8x8 a, b;
                    const half2 l = as_type<half2>((low & 0x03c003c0u) | 0x48004800u), u = as_type<half2>((high & 0x03c003c0u) | 0x48004800u);
                    a.thread_elements()[0] = l.x; a.thread_elements()[1] = l.y; b.thread_elements()[0] = u.x; b.thread_elements()[1] = u.y;
                    FOR_UNROLL (short r = 0; r < RT; ++r) { simdgroup_multiply_accumulate(sum[t][r], a, in[r][s], sum[t][r]); simdgroup_multiply_accumulate(sum[t][r], b, in[r][4 + s], sum[t][r]); }
                }
            }
        }
        FOR_UNROLL (short r = 0; r < RT; ++r) {
            sums[r] += simd_shuffle_xor(sums[r], 2);
            sums[r] += simd_shuffle_xor(sums[r], 4);
            sums[r] += simd_shuffle_xor(sums[r], 16);
        }
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const block_q4_K & from = w[t][g*SPAN/4];
            const float2 scale = float2(from.d, from.dmin)*float2(from.scales[0] & 63, from.scales[4] & 63);
            const float rest = -16*scale.x - scale.y;
            FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e)
                acc[r][t][e] = fma(2*scale.x, sum[t][r].thread_elements()[e], fma(rest, sums[r][e], acc[r][t][e]));
        }
    }
    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}
@NAMES@
"""
NAME = 'template [[host_name("kernel_mp_rows_q4_K_bits_nt%d_rt%d")]] kernel mul_mv_mma_t kernel_mp_rows_q4_K<%d, %d, %d>;'


def kernels():
    """Up to 8 rows take 128 columns with one scale. For 16 rows that needs too many registers."""
    return KERNELS.replace("@NAMES@", "\n".join(NAME % (nt, rt, nt, rt, 2 if rt == 1 else 1) for nt in (1, 2, 4) for rt in (1, 2)))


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
    device = replace_once(device, AUTO, AUTO + "    if ((op->src[0]->ne[0] > 8192 || tiling.rt == 1) && tiling.nt == 4 && mp_checks_on(lib, op)) tiling.nt = 2;     // fewer registers\n")
    device = replace_once(device, BASE, BASE + '    if (mp_checks_on(lib, op)) snprintf(base, 256, "kernel_mp_rows_q4_K_bits_nt%d_rt%d", nt, rt);\n')
    return {**src, DEVICE: INCLUDES + device, FEW: src[FEW] + kernels()}


def write(src, out):
    """One shader text with stock's kernels for few rows and these."""
    from .t_muse_kernel import join
    src, out = Path(src), Path(out)
    files = {FEW: (src / FEW).read_text() + kernels()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "checks.metal").write_text(join(FEW, files, src, {FEW}))


if __name__ == "__main__":
    write(*sys.argv[1:])
