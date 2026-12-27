"""Fuse short-batch sigmoid, power-of-two scaling and four-stream residuals."""

from . import build_proof
from .build_fusion_v5 import HEADER, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "streamInject")
MISC = "kernels/misc.metal"

PATTERN = """
    { GGML_METAL_FUSION_MP_STREAM_INJECT,
      { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST },
      {}, true, mp_stream_inject_check },
"""
CHECK = """
static bool mp_stream_inject_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    const auto * sig = nodes[0];
    const auto * scale = nodes[1];
    const auto * out = nodes[2];
    const auto * gate = sig->src[0];
    const auto * x = out->src[0];
    const auto * residual = out->src[1];
    if (!x || !residual || !gate || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        scale->src[0] != sig || out->src[2] != scale || out->src[3] ||
        ggml_get_op_params_f32(scale,0) != 2.f || ggml_get_op_params_f32(scale,1) != 0.f ||
        !ggml_is_matrix(gate) || gate->ne[0] != 4 || gate->ne[1] != out->ne[2] ||
        gate->type != GGML_TYPE_F32 || gate->nb[0] != 4 || gate->nb[1]%4 ||
        gate->nb[1] < 16 || gate->nb[1] > INT32_MAX ||
        !ggml_are_same_shape(gate,sig) || !ggml_are_same_shape(gate,scale) ||
        !ggml_is_matrix(x) || x->ne[0] != out->ne[0] || x->ne[1] != out->ne[2] ||
        !ggml_are_same_shape(residual,out) || out->ne[1] != 4 || out->ne[3] != 1 ||
        out->ne[2] < 2 || out->ne[2] > 7 || out->ne[0] < 256 || out->ne[0]%256 ||
        ggml_nelements(out) > INT32_MAX || sig->view_src || scale->view_src) return false;
    for (const auto * t : {sig,scale,x,residual,out}) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        for (const auto * t : {x,residual,out,gate}) {
            if (!t->data || uintptr_t(t->data)%(t == gate ? 4 : 8)) return false;
        }
        if (mp_overlaps(x,out) || mp_overlaps(gate,out) || mp_overlaps(residual,out)) return false;
    }
    const ggml_op ops[] = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
    return ggml_can_fuse_subgraph_ext(gf, indices+idx, 3, ops, indices+idx+2, 1);
}
"""

ENCODE = r"""
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_STREAM_INJECT) {
            const auto * out = ctx->node(idx+2);
            const auto * gate = op->src[0];
            const char * name = "kernel_mp_stream_inject";
            auto pipeline = ggml_metal_library_get_pipeline(ctx->lib,name);
            if (!pipeline.pipeline) pipeline = ggml_metal_library_compile_pipeline(ctx->lib,name,name,nullptr);
            if (pipeline.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 128) {
                auto enc = ctx->enc;
                uint32_t shape[] = { uint32_t(out->ne[0]/2), uint32_t(gate->nb[1]/4) };
                ggml_metal_encoder_set_pipeline(enc,pipeline);
                ggml_metal_encoder_set_bytes(enc,shape,sizeof(shape),0);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(gate),1);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(out->src[0]),2);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(out->src[1]),3);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(out),4);
                ggml_metal_encoder_dispatch_threadgroups(enc,shape[0]/128,out->ne[2],1,128,1,1);
                ctx->count_fusions(fusion);
                if (std::getenv("MP_TRACE_VERIFY"))
                    std::fprintf(stderr,"MP_STREAM_INJECT %d %d %u\n",int(out->ne[0]),int(out->ne[2]),shape[1]);
                return 3;
            }
        }
"""

# Keep the gate boundary in FP32. Scale a shared sigmoid by an exact power
# of two before the ordinary residual multiply-add. The gate input is often
# a narrow view at the end of a much wider projection.
SHADER = """
kernel void kernel_mp_stream_inject(
        constant uint2 & shape,
        device const float * gate,
        device const float2 * x,
        device const float2 * residual,
        device float2 * dst,
        uint2 pos [[thread_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sig[4];
    if (tid < 4) {
        const float value = gate[ulong(pos.y)*shape.y + tid];
        sig[tid] = 1 / (1 + exp(-value));
    }
    const float2 xv = x[pos.y*shape.x+pos.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (uint h = 0; h < 4; ++h) {
        const uint i = (pos.y*4u+h)*shape.x + pos.x;
        const float weight = 2.0f*sig[h];
        dst[i] = xv*weight + residual[i];
    }
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    marker = "    GGML_METAL_FUSION_MP_RESIDUAL,"
    src[HEADER] = replace_once(src[HEADER], marker, marker + "\n    GGML_METAL_FUSION_MP_STREAM_INJECT,")
    marker = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(src[TABLE], marker, CHECK + marker + PATTERN)
    s = src[HOST]
    first = s.index("int ggml_metal_op_unary(")
    start = s.index("        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE)", first)
    if "GGML_UNARY_OP_SIGMOID" not in s[first:start]:
        raise ValueError("Missing unary sigmoid fusion dispatch")
    src[HOST] = s[:start] + ENCODE + s[start:]
    src[MISC] += SHADER
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
