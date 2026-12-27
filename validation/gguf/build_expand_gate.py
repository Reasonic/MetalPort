"""Fuse a private broadcast into the following per-stream FP32 gate multiply."""
from . import build_proof
from .build_fusion_v5 import HEADER, NORM, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "expandGate")
CHECK = """
static bool mp_expand_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph *, const int *, int, ggml_metal_fusion_mode mode) {
    const auto * repeat = nodes[0];
    const auto * x = repeat->src[0];
    const auto * y = nodes[1];
    const auto * g = y->src[1];
    if (!x || !g || repeat != y->src[0] || x->ne[1] != 1 ||
        y->ne[0] < 512 || y->ne[0]%512 || y->ne[1] < 2 || y->ne[1] > 32 ||
        y->ne[2] < 1 || y->ne[3] != 1 || ggml_nelements(y) > INT32_MAX ||
        x->ne[0] != y->ne[0] || x->ne[2] != y->ne[2] || x->ne[3] != 1 ||
        g->ne[0] != 1 || g->ne[1] != y->ne[1] || g->ne[2] != y->ne[2] ||
        g->ne[3] != 1 || !ggml_are_same_shape(y, repeat)) return false;
    for (const auto * t: {x,repeat,y,g}) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
        if (mode == GGML_METAL_FUSION_FULL &&
                (!t->data || uintptr_t(t->data)%(t == g ? 4 : 16))) return false;
    }
    return mode == GGML_METAL_FUSION_STRUCTURAL || (!mp_overlaps(x,y) && !mp_overlaps(g,y));
}
"""
PATTERN = """
    { GGML_METAL_FUSION_MP_EXPAND_GATE, { GGML_OP_REPEAT, GGML_OP_MUL },
      {}, false, mp_expand_check },
"""
ENCODE = """
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_EXPAND_GATE) {
            const char * name = "kernel_mp_expand_gate";
            auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
            if (!p.pipeline) p = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
            if (p.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(p) >= 128) {
                const auto * y = ctx->node(idx+1);
                const auto * x = ctx->node(idx)->src[0];
                uint32_t shape[] = {uint32_t(y->ne[0]/4), uint32_t(y->ne[1])};
                auto enc = ctx->enc;
                ggml_metal_encoder_set_pipeline(enc, p);
                ggml_metal_encoder_set_bytes(enc, shape, sizeof(shape), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x), 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(y->src[1]), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(y), 3);
                ggml_metal_encoder_dispatch_threadgroups(enc, shape[0]/128, shape[1], y->ne[2], 128,1,1);
                ctx->count_fusions(fusion);
                return 2;
            }
            fusion = nullptr;
            n_fuse = 1;
        }
"""
SHADER = """
kernel void kernel_mp_expand_gate(constant uint2 & shape,
        device const float4 * x, device const float * g, device float4 * y,
        uint3 pos [[thread_position_in_grid]]) {
    const uint row = pos.z*shape.y+pos.y;
    y[row*shape.x+pos.x] = x[pos.z*shape.x+pos.x]*g[row];
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "expandGate":
        m = "    GGML_METAL_FUSION_NONE = 0,"
        src[HEADER] = replace_once(src[HEADER], m, m+"\n    GGML_METAL_FUSION_MP_EXPAND_GATE,")
        m = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
        src[TABLE] = replace_once(src[TABLE], m, CHECK+m+PATTERN)
        m = "        // snake activation autofuse: mul -> sin -> sqr -> mul -> add"
        src[HOST] = replace_once(src[HOST], m, ENCODE+m)
        src[NORM] += SHADER
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
