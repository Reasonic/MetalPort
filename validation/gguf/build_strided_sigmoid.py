"""Consume an interleaved gate view without a contiguous copy or sigmoid tensor."""

from . import build_proof
from .build_fusion_v5 import HEADER, NORM, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "stridedSigmoid")
CHECK = """
static bool mp_strided_sigmoid_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    const auto * copy = nodes[0];
    const auto * sig = nodes[1];
    const auto * out = nodes[2];
    const auto * gate = copy->src[0];
    const auto * value = out->src[0];
    if (!gate || !value || value == copy || value == sig || sig->src[0] != copy ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || out->src[1] != sig ||
        gate->type != GGML_TYPE_F32 || gate->ne[0]<128 || gate->ne[0]>4096 ||
        gate->ne[0]%128 || gate->ne[1]<1 || gate->ne[1]>65535 ||
        gate->ne[2]<256 || gate->ne[2]>65535 || gate->ne[3]!=1 ||
        gate->nb[0]!=4 || gate->nb[1]<=4*size_t(gate->ne[0]) ||
        gate->nb[1]%16 || gate->nb[1]>UINT32_MAX || gate->nb[2]%16 ||
        gate->nb[2]>UINT32_MAX || gate->nb[2]<size_t(gate->ne[1])*gate->nb[1] ||
        out->ne[0]!=gate->ne[0]*gate->ne[1] || out->ne[1]!=gate->ne[2] ||
        !ggml_is_matrix(out) || ggml_nelements(out)>INT32_MAX) return false;
    for (const auto * t : {copy,sig,value,out}) {
        if (t->type!=GGML_TYPE_F32 || !ggml_are_same_shape(t,out) ||
            !ggml_is_contiguous(t)) return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        for (const auto * t : {gate,value,out}) {
            if (!t->data || uintptr_t(t->data)%16) return false;
        }
        if (mp_overlaps(gate,out) ||
            (out->data!=value->data && mp_overlaps(value,out))) return false;
    }
    // The product reads the sigmoid on its second input. Keep both intermediates
    // private and let the existing host check the full group's memory hazards.
    const ggml_op ops[] = {GGML_OP_CONT,GGML_OP_UNARY,GGML_OP_MUL};
    return ggml_can_fuse_subgraph_ext(gf,indices+idx,3,ops,indices+idx+2,1);
}
"""
PATTERN = """
    { GGML_METAL_FUSION_MP_STRIDED_SIGMOID, { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL },
      {}, true, mp_strided_sigmoid_check },
"""
LAUNCH = r"""
        if (fusion && n == 3 && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_STRIDED_SIGMOID) {
            const auto * gate = op->src[0];
            const auto * out = ctx->node(idx+2);
            const char * name = "kernel_mp_strided_sigmoid";
            auto p = ggml_metal_library_get_pipeline(lib,name);
            if (!p.pipeline) p = ggml_metal_library_compile_pipeline(lib,name,name,nullptr);
            if (p.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(p)>=32) {
                uint32_t dims[4] = {uint32_t(gate->ne[0]/4), uint32_t(gate->ne[1]),
                                    uint32_t(gate->nb[1]/16), uint32_t(gate->nb[2]/16)};
                ggml_metal_encoder_set_pipeline(enc,p);
                ggml_metal_encoder_set_bytes(enc,dims,sizeof(dims),0);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(gate),1);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(out->src[0]),2);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(out),3);
                ggml_metal_encoder_dispatch_threadgroups(enc,dims[0]/32,dims[1],out->ne[1],32,1,1);
                ctx->count_fusions(fusion);
                if (std::getenv("MP_TRACE_VERIFY"))
                    std::fprintf(stderr,"MP_STRIDED_SIGMOID %u %u %d\n",4*dims[0],dims[1],int(out->ne[1]));
                return 3;
            }
        }
"""

# Preserve the FP32 reciprocal result before multiplication. A different lane
# consumes that result, so the multiply cannot turn into value/(1+exp(-x)).
SHADER = """
kernel void kernel_mp_strided_sigmoid(
        constant uint4 & dims,
        device const float4 * gate,
        device const float4 * value,
        device float4 * out,
        uint3 tile [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const ulong src = ulong(tile.z)*dims.w + ulong(tile.y)*dims.z + 32*tile.x;
    const uint dst = (tile.z*dims.y + tile.y)*dims.x + 32*tile.x;
    const float4 x = gate[src + lane];
    const float4 sig = 1 / (1 + exp(-x));
    const float4 factor = simd_shuffle_xor(sig, ushort(16));
    const uint pos = dst + (lane ^ 16u);
    out[pos] = value[pos] * factor;
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    mark = "    GGML_METAL_FUSION_NONE = 0,"
    src[HEADER] = replace_once(
        src[HEADER], mark, mark + "\n    GGML_METAL_FUSION_MP_STRIDED_SIGMOID,"
    )
    mark = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(src[TABLE], mark, CHECK + mark + PATTERN)
    mark = "        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_REPLAY_CONV) {"
    src[HOST] = replace_once(src[HOST], mark, LAUNCH + mark)
    src[NORM] += SHADER
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
