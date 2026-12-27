"""Exact: prompt pieces of 17 to 255 tokens. Small projections in tiles of 8 outputs x 32 tokens, one SIMD group each.

From 17 rows on llama.cpp leaves its few-row kernels. The ordinary kernel then gives one threadgroup 64 outputs x 64 tokens. An
8192x260 layer is 5 threadgroups for 40 cores, each with 256 slices one after the other: 0.5 ms per layer against 0.03 (rows, run
160900). Here the same slices are added in the same order per output, but 33 SIMD groups share the outputs. Weights are unpacked by
the same functions into the same type. Used only while the ordinary kernel has fewer than LIMIT threadgroups.

Modes: fewExact on exact's exactAllRelease, fewTile on the release fastTileChain. With "Quick": the worker of build_t_decode_quick.
With "Audit": a line per use.
"""
import hashlib
import re
from pathlib import Path

from . import build_draft_gate as gate
from . import build_t_decode_quick as quick
from . import build_t_decode_release as release
from . import build_t_exact_prompt as exact
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

PARENTS = {"fewExact": (exact, "exactAllRelease"), "fewTile": (release, "fastTileChain")}
MODES = tuple(m + a for m in PARENTS for a in ("", "Quick", "Audit"))
HASHES = {**exact.HASHES, **release.HASHES}
LIMIT = 100
TENSOR = "kernels/mul_mm_tensor.metal"

KERNEL = r"""
#ifdef GGML_METAL_HAS_TENSOR
// A projection for few tokens: 8 outputs x 32 tokens per SIMD group. Slices of 32 or 64 inputs are added in input order,
// as in kernel_mul_mm_tensor, into the same FP32 sums.
struct mp_few_args { int K, M, N; };
template<typename SA, int SLICE, typename block_q, short nl, void (*unpack)(device const block_q *, short, thread typename value_type_4x4<SA>::type &)>
kernel void kernel_mp_few(constant mp_few_args & a [[buffer(0)]], device const char * w [[buffer(1)]], device float * x [[buffer(2)]],
        device float * dst [[buffer(3)]], constant ulong & stride [[buffer(4)]], threadgroup SA * sa [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort me [[thread_index_in_threadgroup]]) {
    using SA_4x4 = typename value_type_4x4<SA>::type;
    constexpr int R = 8, T = 32, KS = 64;
    const int ra = tg.y*R, rb = tg.x*T, K = a.K;
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    matmul2d<matmul2d_descriptor(T, R, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<1>> mm;
    auto whole = tensor(sa, dextents<int, 2>(SLICE, R), array<int, 2>({1, KS}));
    auto shape = tensor(x, dextents<int, 2>(SLICE, T), array<int, 2>({1, K}));
    auto sum = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(whole), float>();
    // Rows past the end repeat the last one and are never stored.
    device const block_q * row = (device const block_q *)(w + ulong(min(ra + me/4, a.M - 1))*stride);
    for (int k = 0; k < K; k += KS) {
        const int at = k/16 + me%4;
        SA_4x4 part;
        unpack(row + at/nl, short(at%nl), part);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ((threadgroup SA_4x4 *)sa)[me] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (int s = 0; s < KS; s += SLICE) {
            auto inputs = tensor(x + k + s + ulong(rb)*K, dextents<int, 2>(SLICE, a.N - rb), array<int, 2>({1, K}));
            auto weights = tensor(sa + s, dextents<int, 2>(SLICE, R), array<int, 2>({1, KS}));
            mm.run(inputs, weights, sum);
        }
    }
    sum.store(tensor(dst + ulong(rb)*a.M + ra, dextents<int, 2>(min(R, a.M - ra), min(T, a.N - rb)), array<int, 2>({1, a.M})));
}
typedef decltype(kernel_mp_few<half, 64, block_q8_0, 2, dequantize_q8_0>) mp_few_t;
template [[host_name("kernel_mp_few_q8_0")]] kernel mp_few_t kernel_mp_few<half, 64, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_mp_few_q5_K")]] kernel mp_few_t kernel_mp_few<half, 64, block_q5_K, QK_NL, dequantize_q5_K>;
template [[host_name("kernel_mp_few_q6_K")]] kernel mp_few_t kernel_mp_few<half, 64, block_q6_K, QK_NL, dequantize_q6_K>;
template [[host_name("kernel_mp_few_f32")]] kernel mp_few_t kernel_mp_few<half, 64, float4x4, 1, dequantize_f32>;
#if defined(GGML_METAL_HAS_BF16)
typedef decltype(kernel_mp_few<bfloat, 32, bfloat4x4, 1, dequantize_bf16>) mp_few_bf16_t;
template [[host_name("kernel_mp_few_bf16")]] kernel mp_few_bf16_t kernel_mp_few<bfloat, 32, bfloat4x4, 1, dequantize_bf16>;
#endif
#endif
"""

ENCODE = r"""
static bool mp_few_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * w = op->src[0], * x = op->src[1];
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    if (!props->has_tensor || op->src[2] || op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || x->ne[1] < 17 || x->ne[1] > 255 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(op) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(op) || w->ne[0] % 64 || w->ne[0] < 256 || w->ne[0] > 65536 || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED ||
        ((w->ne[1] + 63)/64)*((x->ne[1] + 63)/64) >= MP_FEW_LIMIT ||
        uintptr_t(w->data)%16 || uintptr_t(x->data)%16) return false;
    const char * name = w->type == GGML_TYPE_Q8_0 ? "kernel_mp_few_q8_0" : w->type == GGML_TYPE_Q5_K ? "kernel_mp_few_q5_K" :
        w->type == GGML_TYPE_Q6_K ? "kernel_mp_few_q6_K" : w->type == GGML_TYPE_F32 ? "kernel_mp_few_f32" :
        w->type == GGML_TYPE_BF16 && props->has_bfloat ? "kernel_mp_few_bf16" : nullptr;
    if (!name) return false;
    auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!p.pipeline) p = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 32) return false;
    struct { int K, M, N; } args = { int(w->ne[0]), int(w->ne[1]), int(x->ne[1]) };
    const uint64_t stride = w->nb[1];
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, p);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_set_bytes(enc, (void *) &stride, sizeof(stride), 4);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 1024, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (args.N + 31)/32, (args.M + 7)/8, 1, 32, 1, 1);
    MP_FEW_AUDIT
    return true;
}
"""


def split(mode):
    name = next(m for m in PARENTS if mode.startswith(m))
    return name, mode[len(name):]


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    name, kind = split(mode)
    parent, base = PARENTS[name]
    result = parent.patch_sources(raw, base)
    result[TENSOR] = result[TENSOR] + KERNEL
    audit = 'std::fprintf(stderr, "MP_FEW %s %d %d %d\\n", name, args.K, args.M, args.N);' if kind == "Audit" else ""
    body = ENCODE.replace("MP_FEW_LIMIT", str(LIMIT)).replace("MP_FEW_AUDIT", audit)
    text = replace_once(result[HOST], "static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {\n", body + "static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {\n")
    result[HOST] = replace_once(text, "        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);\n", "        if (mp_few_encode(ctx, op)) return 1;\n        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);\n")
    return result


def place(rental, mode):
    """The library once per base, then the release worker or the quick one."""
    name, kind = split(mode)
    stage = name if kind == "Quick" else mode
    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]
    lib = rental.root / f"build-{stage}-{tag}-library"
    if not lib.exists():
        rental.stage(Path(__file__).stem.removeprefix("build_"), stage).rename(lib)
    dest = rental.root / f"build-{mode}-{tag}-own"
    if not dest.exists():
        if kind == "Quick":
            text, keep = quick.worker_sources((rental.root / "src").resolve()), gate.sources
            gate.sources = lambda _: text
            try:
                gate.build(rental.root / "src", lib, dest, mode)
            finally:
                gate.sources = keep
        else:
            release.build_worker(rental.root / "src", lib, dest)
    return dest


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
