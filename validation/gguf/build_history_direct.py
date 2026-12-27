"""Read the prompt convolution window from history and projection directly."""

from . import build_proof
from .build_fusion_v5 import HEADER, SSM, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "historyDirect")

CHECK = """
static bool mp_history_direct_check(const ggml_metal_fusion * fusion,
        const ggml_tensor * const * nodes, const ggml_cgraph * gf,
        const int * indices, int idx, ggml_metal_fusion_mode mode) {
    // Preserve the existing four-tap prompt graph and activation requirements.
    // The materialized transpose's address is irrelevant once eliminated.
    if (!mp_replay_conv_check(fusion, nodes+2, gf, indices, idx+2,
                              GGML_METAL_FUSION_STRUCTURAL)) return false;
    const auto * cat = nodes[0];
    const auto * hist = cat->src[0];
    const auto * input = cat->src[1];
    const auto * cache = nodes[1];
    const auto * tail = cache->src[0];
    const auto * x = nodes[2]->src[0];
    const auto * filter = nodes[3]->src[1];
    const auto * out = nodes[4];
    if (ggml_get_op_params_i32(cat,0) != 1 || cat->view_src ||
        x->op != GGML_OP_TRANSPOSE || x->src[0] != cat || x->view_src != cat ||
        x->view_offs || x->nb[0] != cat->nb[1] ||
        tail->op != GGML_OP_VIEW || tail->view_src != cat || tail->src[0] != cat ||
        tail->view_offs != size_t(out->ne[1])*cat->nb[1] ||
        !ggml_are_same_shape(tail,hist) || !ggml_are_same_shape(cache,hist) ||
        hist->ne[0] != out->ne[0] || hist->ne[1] != 3 ||
        cat->ne[0] != out->ne[0] || cat->ne[1] != out->ne[1]+3 ||
        !ggml_are_same_shape(input,out) || input->type != GGML_TYPE_F32 ||
        input->nb[0] != 4 || input->nb[1]%4 || input->nb[1]/4 < size_t(out->ne[0]) ||
        input->nb[1]/4 > INT32_MAX) return false;
    for (const auto * t : {cat,hist,tail,cache}) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_matrix(t) || !ggml_is_contiguous(t)) return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        for (const auto * t : {hist,input,filter,cache,out}) {
            if (!t->data || uintptr_t(t->data)%4) return false;
        }
        if (mp_overlaps(cache,out)) return false;
        for (const auto * t : {hist,input,filter}) {
            if (mp_overlaps(t,cache) || mp_overlaps(t,out)) return false;
        }
    }
    // The filtered encoder omits both views. Include them when proving that
    // every use of CONCAT and both intermediates stays inside this fusion.
    const int * ix = indices+idx;
    int raw[] = {ix[0], -1, ix[1], -1, ix[2], ix[3], ix[4]};
    for (int j = ix[0]+1; j < ix[1]; ++j) if (gf->nodes[j] == tail) raw[1] = j;
    for (int j = ix[0]+1; j < ix[2]; ++j) if (gf->nodes[j] == x) raw[3] = j;
    if (raw[1] < 0 || raw[3] < 0) return false;
    const int outputs[] = {ix[1],ix[4]};
    const ggml_op ops[] = {GGML_OP_CONCAT,GGML_OP_VIEW,GGML_OP_CPY,GGML_OP_TRANSPOSE,
                           GGML_OP_CONT,GGML_OP_SSM_CONV,GGML_OP_UNARY};
    return ggml_can_fuse_subgraph_ext(gf, raw, 7, ops, outputs, 2);
}
"""

PATTERN = """
    { GGML_METAL_FUSION_MP_HISTORY_DIRECT,
      { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY },
      {1}, true, mp_history_direct_check },
"""

ENCODE = r"""
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_HISTORY_DIRECT) {
            const auto * input = op->src[1];
            const char * name = "kernel_mp_history_direct";
            auto pipeline = ggml_metal_library_get_pipeline(lib, name);
            if (!pipeline.pipeline) pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            uint32_t dims[] = {uint32_t(input->ne[0]), uint32_t(input->ne[1]),
                               uint32_t(input->nb[1]/4), 0};
            if (std::getenv("MP_TRACE_COPY"))
                std::fprintf(stderr, "MP_HISTORY_DIRECT %u %u %u\n", dims[0], dims[1], dims[2]);
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(input), 2);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+3)->src[1]), 3);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+4)), 4);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+1)), 5);
            ggml_metal_encoder_dispatch_threadgroups(enc, (dims[0]+127)/128, (dims[1]+7)/8, 1, 128, 1, 1);
            ctx->count_fusions(fusion);
            return n;
        }
"""

SHADER = """
kernel void kernel_mp_history_direct(
        constant uint4 & dims,
        device const float * history,
        device const uint * projection,
        device const float * filter,
        device float * result,
        device uint * cache,
        uint2 pos [[thread_position_in_grid]]) {
    const uint channel = pos.x;
    const uint start = pos.y*8;
    if (channel >= dims.x || start >= dims.y) return;
    const float4 weights = float4(*(device const packed_float4 *)(filter + 4ul*channel));
    float4 window;
    if (start == 0) {
        window = float4(0.f, history[channel], history[dims.x+channel], history[2ul*dims.x+channel]);
        FOR_UNROLL (uint j = 0; j < 3; ++j)
            cache[ulong(j)*dims.x+channel] = projection[ulong(dims.y-3+j)*dims.z+channel];
    } else {
        device const uint * prev = projection + ulong(start-3)*dims.z + channel;
        window = as_type<float4>(uint4(0u, prev[0], prev[dims.z], prev[2ul*dims.z]));
    }
    FOR_UNROLL (uint i = 0; i < 8; ++i) {
        if (start+i < dims.y) {
            window = float4(window.yzw, as_type<float>(projection[ulong(start+i)*dims.z+channel]));
            const float v = dot(window, weights);
            result[ulong(start+i)*dims.x+channel] = v/(1.0f + exp(-v));
        }
    }
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    anchor = "    GGML_METAL_FUSION_MP_REPLAY_CONV,"
    src[HEADER] = replace_once(src[HEADER], anchor, anchor + "\n    GGML_METAL_FUSION_MP_HISTORY_DIRECT,")
    anchor = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(src[TABLE], anchor, CHECK + anchor + PATTERN)
    anchor = "        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_STREAM) {"
    src[HOST] = replace_once(src[HOST], anchor, ENCODE + anchor)
    src[SSM] += SHADER
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
