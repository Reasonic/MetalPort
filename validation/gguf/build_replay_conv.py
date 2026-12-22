"""Skip prompt transposes feeding a four-tap convolution and SiLU."""

from pathlib import Path

from .build_fusion_v5 import TABLE, HEADER, SSM
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_verify_routes import HASHES, patch_sources as routes

MODES = ("lanes", "fused")
CHECK = """
static bool mp_replay_conv_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    const auto * copy = nodes[0];
    const auto * conv = nodes[1];
    const auto * out = nodes[2];
    const auto * x = copy->src[0];
    const auto * filter = conv->src[1];
    if (conv->src[0] != copy || out->src[0] != conv || ggml_get_unary_op(out) != GGML_UNARY_OP_SILU ||
        !ggml_are_same_shape(x,copy) || !ggml_are_same_shape(conv,out) ||
        x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) || !ggml_is_matrix(filter) ||
        x->nb[1] != sizeof(float) || x->nb[0]%sizeof(float) || x->nb[0]/sizeof(float) < size_t(x->ne[1]) ||
        x->nb[0]/sizeof(float) > INT32_MAX || filter->ne[0] != 4 || filter->ne[1] != x->ne[1] ||
        !ggml_is_matrix(out) || out->ne[0] != x->ne[1] || out->ne[1]+3 != x->ne[0] ||
        out->ne[0] < 64 || out->ne[0] > INT32_MAX || out->ne[1] < 64 || out->ne[1] > INT32_MAX)
        return false;
    for (const auto * t : {copy, conv, out, filter}) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        for (const auto * t : {x, filter, out}) {
            if (!t->data || uintptr_t(t->data)%sizeof(float)) return false;
        }
        if (mp_overlaps(x,out) || mp_overlaps(filter,out)) return false;
    }
    const ggml_op ops[] = {GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY};
    return ggml_can_fuse_subgraph_ext(gf, indices+idx, 3, ops, indices+idx+2, 1);
}
"""
ENCODE = r"""
    if (op->op == GGML_OP_CONT && ctx->use_fusion()) {
        int n = 1;
        const auto * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_REPLAY_CONV) {
            const auto * x = op->src[0];
            const auto * out = ctx->node(idx+2);
            const char * name = "kernel_mp_replay_conv";
            auto pipeline = ggml_metal_library_get_pipeline(lib, name);
            if (!pipeline.pipeline) pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            uint32_t dims[4] = {uint32_t(out->ne[0]), uint32_t(out->ne[1]), uint32_t(x->nb[0]/4), 0};
            if (std::getenv("MP_TRACE_COPY"))
                std::fprintf(stderr, "MP_REPLAY_CONV %u %u %u\n", dims[0], dims[1], dims[2]);
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x), 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+1)->src[1]), 2);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 3);
            ggml_metal_encoder_dispatch_threadgroups(enc, (dims[0]+127)/128, (dims[1]+7)/8, 1, 128, 1, 1);
            ctx->count_fusions(fusion);
            return n;
        }
    }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = routes(raw, "lanes")
    if mode == "fused":
        src[SSM] += "\n" + Path(__file__).with_name("replay_conv.metal").read_text()
        anchor = "    GGML_METAL_FUSION_MP_STREAM,"
        src[HEADER] = replace_once(
            src[HEADER], anchor, anchor + "\n    GGML_METAL_FUSION_MP_REPLAY_CONV,"
        )
        table = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
        src[TABLE] = replace_once(
            src[TABLE],
            table,
            CHECK
            + table
            + """
    { GGML_METAL_FUSION_MP_REPLAY_CONV, {GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY},
      {}, true, mp_replay_conv_check },""",
        )
        anchor = "    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);"
        i = src[HOST].index(anchor, src[HOST].index("int ggml_metal_op_cpy("))
        src[HOST] = src[HOST][:i] + ENCODE + src[HOST][i:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
