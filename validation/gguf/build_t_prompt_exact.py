"""Exact prompt changes on top of exactStack.

A Q8_0 projection with few outputs (8192 -> 260 in Qwen4) fills only 80 threadgroups at
the usual 64 x 128 tile. A 40-core GPU then waits for a few long loops, and the last
tile spends a full pass on four rows. Sums do not depend on the tile shape, so smaller
tiles and a separate kernel for the last rows give the same bits.

slimTiles unpacks weights in threadgroup memory. slimStage unpacks them once per product
into scratch space behind the output and multiplies from there.

foldHistory and foldGate bring back two fusions that two-pair request screens could not
resolve: the convolution reads its window without building a joined copy, and the
recurrent output applies RMS norm, gamma and sigmoid gate in one pass. Modes joined with an underscore stack.
"""
from . import build_exact_stack as parent
from . import build_history_direct as history
from . import build_norm_gate as gate
from .build_fusion_v5 import HEADER, NORM, SSM, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_projection_stage import BUFFER

BUFFER_HASH = "d49a37498738bafdb580b4b3dad537966973909f762f97b96e02e2dad38d2a2a"
HASHES = {**parent.HASHES, BUFFER: BUFFER_HASH}
PARTS = ("slimTiles", "slimStage", "foldHistory", "foldGate")
STACKS = ("foldHistory_foldGate", "slimTiles_foldHistory_foldGate", "slimStage_foldHistory_foldGate")
MODES = tuple(m + a for m in PARTS + STACKS for a in ("", "Audit"))

SHADER = r"""
// Q8_0 projections with few outputs. Each 32- or 64-wide slice is added in input order, as in the ordinary kernel.
struct mp_slim_args { int K, M, N, base; };
kernel void kernel_mp_slim_expand(constant mp_slim_args & a [[buffer(0)]], device const block_q8_0 * w [[buffer(1)]],
        device half4x4 * out [[buffer(2)]], uint at [[thread_position_in_grid]]) {
    half4x4 tile;
    dequantize_q8_0(w + at/2, short(at%2), tile);
    out[at] = tile;
}
template<int R, int T, int S, int KS, bool STAGED>
kernel void kernel_mp_slim(constant mp_slim_args & a [[buffer(0)]], device const block_q8_0 * w [[buffer(1)]], device float * x [[buffer(2)]],
        device float * dst [[buffer(3)]], device half * wide [[buffer(4)]], threadgroup half * sa [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort me [[thread_index_in_threadgroup]]) {
    constexpr int NT = 32*S, PER = KS/16, COUNT = R*PER, EACH = (COUNT + NT - 1)/NT;
    const int ra = a.base + tg.y*R, rb = tg.x*T, K = a.K;
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    matmul2d<matmul2d_descriptor(T, R, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> mm;
    auto tw = tensor(sa, dextents<int, 2>(KS, R));
    auto shape = tensor(x, dextents<int, 2>(KS, T), array<int, 2>({1, K}));
    auto sum = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(tw), float>();
    for (int k = 0; k < K; k += KS) {
        auto inputs = tensor(x + k + ulong(rb)*K, dextents<int, 2>(KS, a.N - rb), array<int, 2>({1, K}));
        if (STAGED) {
            auto weights = tensor(wide + k + ulong(ra)*K, dextents<int, 2>(KS, R), array<int, 2>({1, K}));
            mm.run(inputs, weights, sum);
        } else {
            half4x4 part[EACH];
            FOR_UNROLL (int j = 0; j < EACH; ++j) {
                const int i = me + j*NT;
                if (i >= COUNT) continue;
                const int at = k/16 + i%PER;    // rows past the end repeat the last one and are never stored
                dequantize_q8_0(w + min(ra + i/PER, a.M - 1)*(K/32) + at/2, short(at%2), part[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (int j = 0; j < EACH; ++j) if (me + j*NT < COUNT) ((threadgroup half4x4 *)sa)[me + j*NT] = part[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(inputs, tw, sum);
        }
    }
    sum.store(tensor(dst + ulong(rb)*a.M + ra, dextents<int, 2>(min(R, a.M - ra), min(T, a.N - rb)), array<int, 2>({1, a.M})));
}
typedef decltype(kernel_mp_slim<64, 64, 4, 32, false>) mp_slim_t;
template [[host_name("kernel_mp_slim_tile")]] kernel mp_slim_t kernel_mp_slim<64, 64, 4, 32, false>;
template [[host_name("kernel_mp_slim_tail")]] kernel mp_slim_t kernel_mp_slim<8, 64, 2, 64, false>;
template [[host_name("kernel_mp_slim_tile_staged")]] kernel mp_slim_t kernel_mp_slim<64, 64, 4, 32, true>;
template [[host_name("kernel_mp_slim_tail_staged")]] kernel mp_slim_t kernel_mp_slim<8, 32, 1, 64, true>;
"""

ELIGIBLE = r"""
// Few enough 64 x 128 tiles that a large GPU cannot spread them evenly.
static bool mp_slim_fits(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || !op->src[0] || !op->src[1] || op->src[2]) return false;
    const auto * w = op->src[0], * x = op->src[1];
    return w->type == GGML_TYPE_Q8_0 && x->type == GGML_TYPE_F32 && ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_matrix(op) &&
        ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(op) && w->ne[0] == x->ne[0] &&
        op->ne[0] == w->ne[1] && op->ne[1] == x->ne[1] && ggml_prec_get_src(op, 1) == GGML_PREC_UNDEFINED &&
        w->ne[0] >= @K@ && w->ne[0] <= 65536 && w->ne[0] % 64 == 0 && w->ne[1] >= 64 && w->ne[1] <= 512 &&
        x->ne[1] >= 1024 && x->ne[1] <= 65536 && ((w->ne[1] + 63)/64)*((x->ne[1] + 127)/128) <= 128;
}
"""
SCRATCH = r"""
static size_t mp_slim_bytes(const ggml_tensor * op) {
    if (!mp_slim_fits(op)) return 0;
    const int64_t rem = op->src[0]->ne[1] % 64, rows = op->src[0]->ne[1] + (rem == 0 ? 0 : rem <= 8 ? 8 - rem : 64 - rem);
    return 16 + rows*op->src[0]->ne[0]*sizeof(ggml_fp16_t);
}
"""

LAUNCH = r"""
static bool mp_slim_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    if (!props->has_tensor || props->max_theadgroup_memory_size < 4096 || !mp_slim_fits(op) ||
        uintptr_t(op->src[0]->data)%2 || uintptr_t(op->src[1]->data)%16) return false;
    const bool staged = @STAGED@;
    auto get = [&](const char * name) {
        auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
        return p.pipeline ? p : ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    };
    auto tile = get(staged ? "kernel_mp_slim_tile_staged" : "kernel_mp_slim_tile");
    auto tail = get(staged ? "kernel_mp_slim_tail_staged" : "kernel_mp_slim_tail");
    if (!tile.pipeline || !tail.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(tile) < 128 ||
        ggml_metal_pipeline_max_theads_per_threadgroup(tail) < 64) return false;
    struct { int K, M, N, base; } args = { int(op->src[0]->ne[0]), int(op->src[0]->ne[1]), int(op->src[1]->ne[1]), 0 };
    const bool narrow = args.M % 64 && args.M % 64 <= 8;
    auto enc = ctx->enc;
    auto wide = ggml_metal_get_buffer_id(op);
    @STAGE@
    auto run = [&](ggml_metal_pipeline_with_params p, int base, int tiles, int tokens, int groups) {
        args.base = base;
        ggml_metal_encoder_set_pipeline(enc, p);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
        ggml_metal_encoder_set_buffer(enc, wide, 4);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 4096, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (args.N + tokens - 1)/tokens, tiles, 1, 32*groups, 1, 1);
    };
    // Both dispatches write different rows of the same output, so they may overlap.
    run(tile, 0, narrow ? args.M/64 : (args.M + 63)/64, 64, 4);
    if (narrow) run(tail, args.M/64*64, 1, staged ? 32 : 64, staged ? 1 : 2);
    @TRACE@
    return true;
}
"""
STAGE = r"""
    auto expand = get("kernel_mp_slim_expand");
    if (!expand.pipeline || !op->buffer || ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(op->buffer), op) <
        ggml_nbytes(op) + mp_slim_bytes(op)) return false;
    wide.offs = GGML_PAD(wide.offs + ggml_nbytes(op), 16);
    ggml_metal_encoder_set_pipeline(enc, expand);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, wide, 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, int(int64_t(args.K)*args.M/512), 1, 1, 32, 1, 1);
    ggml_metal_encoder_memory_barrier(enc);
"""
TRACE = r"""std::fprintf(stderr, "MPTRACE SLIM %d %d %d\n", args.K, args.M, args.N);"""


def slim(src, staged, audit):
    src[MATMUL] += "\n#ifdef GGML_METAL_HAS_TENSOR" + SHADER + "#endif\n"
    rule = ELIGIBLE.replace("@K@", "2048" if staged else "4096") + (SCRATCH if staged else "")
    launch = LAUNCH.replace("@STAGED@", str(staged).lower()).replace("@STAGE@", STAGE if staged else "").replace("@TRACE@", TRACE if audit else "")
    mark = "static int ggml_metal_op_mul_mat_impl("
    src[HOST] = replace_once(src[HOST], mark, rule + launch + mark)
    mark = "        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);"
    src[HOST] = replace_once(src[HOST], mark, "        if (mp_slim_encode(ctx, op)) return 1;\n" + mark)
    if staged:
        mark = "static size_t ggml_backend_metal_buffer_type_get_alloc_size("
        src[BUFFER] = replace_once(src[BUFFER], mark, rule + mark)
        mark = "    // some operations require additional memory for fleeting data:"
        src[BUFFER] = replace_once(src[BUFFER], mark, "    res += mp_slim_bytes(tensor);\n" + mark)


def fuse(src, name, fold, encode, before, shader):
    src[HEADER] = replace_once(src[HEADER], parent.NONE, parent.NONE + f"\n    GGML_METAL_FUSION_{name},")
    src[TABLE] = replace_once(src[TABLE], parent.FUSIONS, fold.CHECK + parent.FUSIONS + fold.PATTERN)
    src[HOST] = replace_once(src[HOST], before, encode + before)
    src[shader] += fold.SHADER


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    parts = mode.removesuffix("Audit").split("_")
    src = parent.patch_sources({f: raw[f] for f in parent.HASHES}, "exactStackAudit" if audit else "exactStack")
    src[BUFFER] = raw[BUFFER]
    for part in parts:
        if part.startswith("slim"):
            slim(src, part == "slimStage", audit)
        elif part == "foldHistory":
            fuse(src, "MP_HISTORY_DIRECT", history, history.ENCODE,
                 "        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_STREAM) {", SSM)
        else:
            fuse(src, "MP_NORM_GATE", gate, gate.HOST_CODE,
                 "        if (fusion && (ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL ||", NORM)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
