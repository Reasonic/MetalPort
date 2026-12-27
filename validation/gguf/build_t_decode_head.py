"""Two-step output head: rank all tokens with the high bits of the weights, then score the
blocks of 32 tokens that can still win with the full weights.

headDraft: only the drafter's head, on t_prompt_short:shortAll. Proposals may change in rare
cases, the target still scores every token in full and picks it, so output stays exact.
headTile: drafter and target, on shortTile. OPTIONAL: scores further than MARGIN below the best
one stay approximate, and the best one is wrong if the first pass misplaces it by more than that.
Costs one copy of 82 bytes per 256 weights, 163 MB for this model, made at the first use.
"""
import hashlib

from . import build_t_decode_stack as stack
from . import t_decode_head_kernel as source
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_weight_planes import OBJC
from .build_t_decode_tile import TILE
from .t_decode_tile_kernel import DECODE, DENSE

SOURCE_SHA = "a39783e0daea"
if hashlib.sha256((source.KERNEL + stack.PARENTS_SHA).encode()).hexdigest()[:12] != SOURCE_SHA:
    raise ImportError("Kernel or parent changed: update SOURCE_SHA")

KERNEL = "\n#ifdef GGML_METAL_HAS_TENSOR\n" + DECODE + DENSE + source.HEAD + source.TILE + "#endif\n"   # for the probe
MARGIN = {"draft": 4.0, "target": 12.0}
GROUPS = 4
HASHES = stack.HASHES
MODES = ("headDraft", "headTile", "headTileDraft")

STORE = r"""
// The high bits of one read-only weight, owned by the buffer that holds it. Scratch follows the rows.
struct mp_head_copy { const void * source; size_t bytes; id<MTLBuffer> data; struct mp_head_copy * next; };
struct ggml_metal_buffer_id mp_head_stored(ggml_metal_buffer_t buf, const struct ggml_tensor * t,
        struct ggml_metal_pipeline_with_params pipeline, size_t rows_bytes) {
    static NSObject * lock;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ lock = [NSObject new]; });
    const struct ggml_metal_buffer_id miss = {nil, 0};
    @synchronized(lock) {
        for (struct mp_head_copy * e = buf->mp_head; e; e = e->next)
            if (e->source == t->data && e->bytes == ggml_nbytes(t)) return (struct ggml_metal_buffer_id){e->data, 0};
        const struct ggml_metal_buffer_id from = ggml_metal_buffer_get_id(buf, t);
        if (!from.metal || !pipeline.pipeline) return miss;
        id<MTLBuffer> data = [buf->dev->mtl_device newBufferWithLength:rows_bytes + 256 options:MTLResourceStorageModePrivate];
        struct mp_head_copy * e = data ? calloc(1, sizeof(*e)) : NULL;
        if (!e) { [data release]; return miss; }
        const int dims[4] = {(int) t->ne[0], (int) t->ne[1], 0, 0};
        @autoreleasepool { // its own queue, because the shared one may hold buffers that are still being encoded
            id<MTLCommandQueue> queue = [buf->dev->mtl_device newCommandQueue];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline.pipeline->obj];
            [enc setBytes:dims length:sizeof(dims) atIndex:0];
            [enc setBuffer:from.metal offset:from.offs atIndex:1];
            [enc setBuffer:data offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(dims[1], 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const bool ok = cb.status == MTLCommandBufferStatusCompleted;
            [queue release];
            if (!ok) { [data release]; free(e); return miss; }
        }
        e->source = t->data;
        e->bytes = ggml_nbytes(t);
        e->data = data;
        e->next = buf->mp_head;
        buf->mp_head = e;
        return (struct ggml_metal_buffer_id){data, 0};
    }
}
"""

ENCODE = r"""
extern "C" ggml_metal_buffer_id mp_head_stored(ggml_metal_buffer_t, const ggml_tensor *, ggml_metal_pipeline_with_params, size_t);
static ggml_metal_pipeline_with_params mp_head_pipeline(ggml_metal_op_t ctx, const char * name) {
    auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
    return p.pipeline ? p : ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
}
static bool mp_head_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * w = op->src[0], * x = op->src[1];
    if (std::strcmp(op->name, "result_output") || std::strcmp(w->name, "output.weight") || w->type != GGML_TYPE_Q6_K ||
        x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(op) || w->ne[0] % 256 || w->ne[0] > 4096 || w->ne[1] % 32 || w->ne[1] < 65536 ||
        w->op != GGML_OP_NONE || w->view_src || !w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    const int tokens = int(x->ne[1]), rows = int(w->ne[1]);
    const bool draft = ctx->mp_draft_rows > 0 && tokens == 1 && ctx->mp_draft_rows < rows;
    const bool check = @TARGET@ && !draft && tokens >= 2 && tokens <= 8 && tokens == ctx->mp_verify_width && ggml_metal_device_get_props(ctx->dev)->has_tensor;
    if (!draft && !check) return false;
    auto first = mp_head_pipeline(ctx, draft ? "kernel_mp_head_one" : "kernel_mp_head_tile_@GROUPS@");
    auto second = mp_head_pipeline(ctx, "kernel_mp_head_second"), reset = mp_head_pipeline(ctx, "kernel_mp_head_reset");
    const int threads = draft ? 64 : 32*@GROUPS@;
    if (!first.pipeline || !second.pipeline || !reset.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(first) < threads) return false;
    const size_t bytes = size_t(rows)*(w->ne[0]/256)*82;
    auto copy = mp_head_stored((ggml_metal_buffer_t) w->buffer->context, w, mp_head_pipeline(ctx, "kernel_mp_head_copy"), bytes);
    if (!copy.metal) return false;
    auto top = copy;
    top.offs += GGML_PAD(bytes, 128) + (draft ? 64 : 0); // the two contexts never share a slot
    struct { int K, M, tokens, limit; float margin; } a = {int(w->ne[0]), rows, tokens, draft ? ctx->mp_draft_rows : rows, draft ? @DRAFT@f : @CHECK@f};
    const auto in = ggml_metal_get_buffer_id(x), out = ggml_metal_get_buffer_id(op), full = ggml_metal_get_buffer_id(w);
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, reset);
    ggml_metal_encoder_set_buffer(enc, top, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 8, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, first);
    ggml_metal_encoder_set_bytes(enc, &a, sizeof(a), 0);
    ggml_metal_encoder_set_buffer(enc, copy, 1);
    ggml_metal_encoder_set_buffer(enc, in, 2);
    ggml_metal_encoder_set_buffer(enc, out, 3);
    ggml_metal_encoder_set_buffer(enc, top, 4);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, draft ? size_t(GGML_PAD(a.K/4, 16)) : size_t(@GROUPS@)*tokens*128, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, draft ? (rows + 63)/64 : rows/32, 1, 1, threads, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, second);
    ggml_metal_encoder_set_buffer(enc, full, 1);
    ggml_metal_encoder_dispatch_threadgroups(enc, a.limit/32, 1, 1, 32, 1, 1);
    if (std::getenv("MP_TRACE_VERIFY")) std::fprintf(stderr, "MP_HEAD %d %d %d\n", tokens, a.limit, rows);
    return true;
}
"""


def add(src, target, tiles):
    """target: also use it for checks of 2 to 8 tokens. tiles: the stack already carries the tile kernels."""
    encode = ENCODE
    for k, v in {"@TARGET@": str(target).lower(), "@GROUPS@": GROUPS, "@DRAFT@": MARGIN["draft"], "@CHECK@": MARGIN["target"]}.items():
        encode = encode.replace(k, str(v))
    mark = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {"
    host = replace_once(src[HOST], mark, encode + mark)
    mark = "    const int n_fuse = ggml_metal_op_mul_mat_impl(ctx, idx);"
    src[HOST] = replace_once(host, mark, "    if (mp_head_encode(ctx, ctx->node(idx))) return 1;\n" + mark)
    mark = "struct ggml_metal_buffer {"
    obj = replace_once(src[OBJC], mark, "struct mp_head_copy;\n" + mark + "\n    struct mp_head_copy * mp_head;")
    mark = "void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {\n    @autoreleasepool {"
    src[OBJC] = replace_once(obj, mark, STORE + mark + """
        while (buf->mp_head) {
            struct mp_head_copy * e = buf->mp_head;
            buf->mp_head = e->next;
            [e->data release];
            free(e);
        }""")
    src[TILE] += "\n#ifdef GGML_METAL_HAS_TENSOR\n" + ("" if tiles else DECODE) + source.HEAD + source.TILE + "#endif\n"
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    tiles = mode != "headDraft"
    src = stack.patch_sources(raw, "shortTile" if tiles else "shortExact")
    if OBJC not in src:
        src[OBJC] = raw[OBJC]
    return add(src, mode == "headTile", tiles)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
