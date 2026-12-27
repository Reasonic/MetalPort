"""Fold a private per-token gated branch into the residual input add."""

from . import build_proof
from .build_fusion_v5 import HEADER, NORM, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "streamFold")

# Register a safe chain. The stock matcher checks output visibility, external
# consumers, views and memory ranges before accepting this two-node span.
PATTERN = """
    { GGML_METAL_FUSION_MP_STREAM_FOLD, { GGML_OP_MUL, GGML_OP_ADD },
      {}, false, mp_stream_fold_check },
"""

CHECK = """
static bool mp_stream_fold_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph *, const int *, int, ggml_metal_fusion_mode mode) {
    // Require the same two-node chain for planning and dispatch. The
    // allocator has not assigned storage at structural-check time.
    const auto * product = nodes[0];
    const auto * out = nodes[1];
    const auto * x = product->src[0];
    const auto * gate = product->src[1];
    const auto * skip = out->src[0];
    if (!x || !gate || !skip || skip == product || out->src[1] != product ||
        gate->op != GGML_OP_UNARY || ggml_get_unary_op(gate) != GGML_UNARY_OP_SIGMOID ||
        out->ne[0] < 512 || out->ne[0]%512 || out->ne[1] < 256 ||
        out->ne[2] != 1 || out->ne[3] != 1 || ggml_nelements(out) > INT32_MAX ||
        gate->ne[0] != 1 || gate->ne[1] != out->ne[1] || gate->ne[2] != 1 || gate->ne[3] != 1 ||
        gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate)) return false;
    for (const auto * t : {x, skip, product, out}) {
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, out) ||
            !ggml_is_contiguous(t)) return false;
        if (mode == GGML_METAL_FUSION_FULL && (!t->data || uintptr_t(t->data)%16)) return false;
    }
    if (mode == GGML_METAL_FUSION_STRUCTURAL) return true;
    if (!gate->data || uintptr_t(gate->data)%4 || mp_overlaps(gate, out)) return false;
    // Exact in-place rows are safe. The cross-thread handoff completes all
    // x reads before a block overwrites its own range, with one writer per skip.
    for (const auto * t : {x, skip}) {
        if (t->data != out->data && mp_overlaps(t, out)) return false;
    }
    return true;
}
"""

ENCODE = r"""
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_STREAM_FOLD) {
            const char * name = "kernel_mp_stream_fold";
            auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
            if (!p.pipeline) p = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
            if (p.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(p) >= 128) {
                const auto * product = ctx->node(idx);
                const auto * out = ctx->node(idx+1);
                auto enc = ctx->enc;
                uint32_t width = uint32_t(out->ne[0]/4);
                ggml_metal_encoder_set_pipeline(enc, p);
                ggml_metal_encoder_set_bytes(enc, &width, sizeof(width), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(product->src[0]), 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(product->src[1]), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out->src[0]), 3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 4);
                ggml_metal_encoder_dispatch_threadgroups(enc, width/128, out->ne[1], 1, 128, 1, 1);
                ctx->count_fusions(fusion);
                if (std::getenv("MP_TRACE_VERIFY"))
                    std::fprintf(stderr, "MP_STREAM_FOLD %d %d\n", int(out->ne[0]), int(out->ne[1]));
                return 2;
            }
            n_fuse = 1;
            fusion = nullptr;
        }
"""

SHADER = """
// Preserve the FP32 rounding boundary of the two original operations. Each
// SIMD group reads a different group's rounded products, preventing an FMA.
kernel void kernel_mp_stream_fold(
        constant uint & width,
        device const float4 * x,
        device const float * gate,
        device const float4 * skip,
        device float4 * out,
        uint2 tile [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint base = tile.y*width + tile.x*128u;
    threadgroup float4 product[128];
    product[tid] = x[base + tid] * gate[tile.y];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint peer = tid ^ 64u;
    out[base + peer] = skip[base + peer] + product[peer];
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    marker = "    GGML_METAL_FUSION_NONE = 0,"
    src[HEADER] = replace_once(
        src[HEADER], marker, marker + "\n    GGML_METAL_FUSION_MP_STREAM_FOLD,"
    )
    marker = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(src[TABLE], marker, CHECK + marker + PATTERN)
    marker = "        // snake activation autofuse: mul -> sin -> sqr -> mul -> add"
    src[HOST] = replace_once(src[HOST], marker, ENCODE + marker)
    src[NORM] += SHADER
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
