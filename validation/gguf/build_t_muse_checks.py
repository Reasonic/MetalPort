"""Faster checks of 9 to 16 drafted tokens on the matrix unit of M5. NOT bit-exact, fast mode only.

  museFewHalf   museWideWalk of build_t_muse, and dense Q4_K products of 9 to 16 rows take the kernel below

Stock runs so few rows on the usual cores, 9 to 16 rows as one tile that costs nearly twice as much as 8. Here the matrix unit
reads the packed 4-bit codes from the file's blocks and multiplies them with the inputs as half, so the usual cores unpack
nothing. Weights stay exact. Each 256 inputs have their own scale, and their rounding to half is the main new error.
A weight is d*q - m, so out = sum over blocks of step*(d*sum(x*q) - m*sum(x)). That needs blocks whose eight groups share a
scale and a minimum, as in the published Muse file. Any other tensor keeps stock's kernel, and so do 1 to 8 rows.

Kernels alone, 16 rows on an M5 with 10 cores, best of 12 (output head: of 5), rms difference to stock 0.02%:
  6656 x 19968   1.23 -> 0.79 ms
  19968 x 6656   1.25 -> 0.78 ms
  6656 x 4096    0.29 -> 0.17 ms
  6656 x 202048  12.24 -> 7.79 ms
With 8 rows it takes about as long as with 16, and stock is as fast or faster. The whole model has not run yet.

usage: python -m validation.gguf.build_t_muse_checks METAL_SRC FOLDER   writes FOLDER/few.metal for t_muse_rows.mm
"""
import sys
from pathlib import Path

from . import build_t_muse as muse
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

HASHES = muse.HASHES
MODES = ("museFewHalf",)
KERNELS = r"""
#if defined(GGML_METAL_HAS_TENSOR) && defined(__HAVE_INT4B_FORMAT_TYPE__)
// One threadgroup of 32 for a block of 256 inputs. info: the scale of the block and the sum of its rounded inputs.
kernel void kernel_mp_halves(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device half2 * out [[buffer(2)]], device float2 * info [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const ulong at = ulong(tg.y)*a.K + tg.x*256;
    x += at; out += at/2;
    float2 v[4];
    FOR_UNROLL (short g = 0; g < 4; ++g) v[g] = float2(x[64*g + lane], x[64*g + 32 + lane]);
    const float4 top = max(max(abs(float4(v[0], v[1])), abs(float4(v[2], v[3]))), 1e-30f);
    const float step = simd_max(max(max(top.x, top.y), max(top.z, top.w)))/256, scale = 1/step;
    float2 total = 0;
    FOR_UNROLL (short g = 0; g < 4; ++g) { const half2 h = half2(v[g]*scale); out[32*g + lane] = h; total += float2(h); }
    const float all = simd_sum(total.x + total.y);
    if (lane == 0) info[tg.y*(a.K/256) + tg.x] = float2(step, all*step);
}

kernel void kernel_mp_few_half_r32g2_q4_K_16(constant mp_int8_args & a [[buffer(0)]], device uchar * w [[buffer(1)]], device half * x [[buffer(2)]],
        device const float2 * info [[buffer(3)]], device float * dst [[buffer(4)]],
        threadgroup float * parts [[threadgroup(0)]], threadgroup float2 * rows [[threadgroup(1)]], threadgroup float * scales [[threadgroup(2)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int TOKENS = 16, TILE = 32, GROUPS = 2, BATCH = 8, THREADS = 32*GROUPS, SHARE = THREADS/TILE, MINE = TOKENS/SHARE;
    const int ra = tg.y*TILE, blocks = a.K/256, bytes = blocks*int(sizeof(block_q4_K));
    const ushort row = t/SHARE, lane = t%SHARE;
    matmul2d<matmul2d_descriptor(TOKENS, TILE, 256, false, true, true, matmul2d_descriptor::mode::multiply), execution_simdgroups<GROUPS>> mm;
    w += ulong(ra)*bytes;
    device const block_q4_K * mine = (device const block_q4_K *)(w + ulong(row)*bytes);
    float sum[32] = {}, rest[MINE] = {};
    for (int first = 0; first < blocks; first += BATCH) {
        const int count = min(BATCH, blocks - first);
        // Scales of the next eight blocks at once, so there are two barriers for eight products.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < count; ++j) {
            device const block_q4_K & from = mine[first + j];
            const float2 r = float2(from.d, from.dmin)*float2(from.scales[0] & 63, from.scales[4] & 63);
            if (lane == 0) rows[j*TILE + row] = r;
            FOR_UNROLL (ushort k = 0; k < MINE; ++k) { const int n = lane*MINE + k; if (n < a.N) rest[k] += r.y*info[n*blocks + first + j].y; }
        }
        for (int i = t; i < TOKENS*count; i += THREADS) scales[i] = i%TOKENS < a.N ? info[(i%TOKENS)*blocks + first + i/TOKENS].x : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < count; ++j) {
            const int b = first + j;
            auto inputs = tensor(x + b*256, dextents<int, 2>(256, a.N), array<int, 2>({1, a.K}));
            auto weights = tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(w + ulong(b)*sizeof(block_q4_K) + 16, dextents<int, 2>(256, TILE), array<int, 2>({1, 2*bytes}));
            auto c = mm.get_destination_cooperative_tensor<decltype(inputs), decltype(weights), float>();
            mm.run(inputs, weights, c);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < c.get_capacity(); ++i) if (i < 32 && c.is_valid_element(i)) {
                auto at = c.get_multidimensional_index(i);
                sum[i] += rows[j*TILE + at[0]].x*scales[j*TOKENS + at[1]]*c[i];
                if (b == blocks - 1) parts[at[1]*TILE + at[0]] = sum[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (ushort k = 0; k < MINE; ++k) {
        const int n = lane*MINE + k;
        if (n < a.N) dst[ulong(n)*a.M + ra + row] = parts[n*TILE + row] - rest[k];
    }
}
#endif
"""

HOST_CODE = r"""
// Rounded inputs, then scale and sum of every 256 of them, behind the output.
static bool mp_check_plan(const ggml_tensor * op, size_t & inputs, size_t & info, size_t & total) {
    const auto * w = op->src[0], * x = op->src[1];
    if (op->op != GGML_OP_MUL_MAT || !w || !x || w->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        x->ne[1] < 9 || x->ne[1] > 16 || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(op) || op->view_src || ggml_prec_get_src(op, 1) == GGML_PREC_F32 || ggml_get_src_scale(op, 0) ||
        w->ne[0] < 1024 || w->ne[0] > 65536 || w->ne[0] % 256 || w->ne[1] < 256 || w->ne[1] % 32) return false;
    inputs = GGML_PAD(ggml_nbytes(op), 256);
    info = inputs + GGML_PAD(size_t(ggml_nelements(x))*2, 256);
    total = info + size_t(ggml_nelements(x))/256*2*sizeof(float);
    return true;
}
static size_t mp_check_extra(const ggml_tensor * op) {
    size_t inputs, info, total;
    return mp_check_plan(op, inputs, info, total) ? total - ggml_nbytes(op) : 0;
}
static bool mp_check_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    size_t inputs, info, total;
    if (!ggml_metal_device_get_props(ctx->dev)->has_tensor || !mp_check_plan(op, inputs, info, total) || !mp_muse_uniform(op->src[0])) return false;
    auto prepare = mp_late_pipeline(ctx, "kernel_mp_halves"), matmul = mp_late_pipeline(ctx, "kernel_mp_few_half_r32g2_q4_K_16");
    if (!prepare.pipeline || !matmul.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(matmul) < 64) return false;
    int dims[4] = {int(op->src[0]->ne[0]), int(op->ne[0]), int(op->ne[1]), 0};
    const auto dst = ggml_metal_get_buffer_id(op);
    auto at = [&](size_t offset) { auto b = dst; b.offs += offset; return b; };
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, prepare);
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 1);
    ggml_metal_encoder_set_buffer(enc, at(inputs), 2);
    ggml_metal_encoder_set_buffer(enc, at(info), 3);
    ggml_metal_encoder_dispatch_threadgroups(enc, dims[0]/256, dims[2], 1, 32, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, matmul);
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, at(inputs), 2);
    ggml_metal_encoder_set_buffer(enc, at(info), 3);
    ggml_metal_encoder_set_buffer(enc, dst, 4);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*16*4, 0);    // results
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*8*8, 1);     // scale and minimum of the rows, eight blocks
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 16*8*4, 2);     // scales of the inputs, eight blocks
    ggml_metal_encoder_dispatch_threadgroups(enc, 1, dims[1]/32, 1, 64, 1, 1);
    @TRACE@
    return true;
}
"""


def checks(src, audit=False):
    """On top of a fast mode of build_t_muse, which brings the test for blocks whose groups share a scale."""
    code = HOST_CODE.replace("@TRACE@", r'std::fprintf(stderr, "MPTRACE CHECK %d %d %d\n", dims[0], dims[1], dims[2]);' if audit else "")
    host = replace_once(src[HOST], muse.EXTRA_HEAD, code + muse.EXTRA_HEAD)
    host = replace_once(host, " : mp_muse_extra(op);", " : std::max(mp_muse_extra(op), mp_check_extra(op));")
    host = replace_once(host, muse.CALL, "    if (mp_check_encode(ctx, op)) return 1;\n" + muse.CALL)
    return {**src, HOST: host, MATMUL: src[MATMUL] + KERNELS}


def patch_sources(raw, mode):
    if mode.removesuffix("Audit") not in MODES:
        raise ValueError(mode)
    return checks(muse.patch_sources(raw, "museWideWalk"), mode.endswith("Audit"))


def write(src, out):
    """One shader text with stock's kernels for few rows and the new one."""
    from .t_muse_kernel import join
    src, out = Path(src), Path(out)
    files = patch_sources({name: (src / name).read_text() for name in HASHES}, MODES[0])
    seen = {MATMUL}
    text = join(MATMUL, files, src, seen)
    out.mkdir(parents=True, exist_ok=True)
    (out / "few.metal").write_text(text + join("kernels/mul_mv_mma.metal", files, src, seen | {"kernels/mul_mv_mma.metal"}))


if __name__ == "__main__":
    write(*sys.argv[1:]) if len(sys.argv) == 3 else build_variants(MODES, HASHES, patch_sources)
