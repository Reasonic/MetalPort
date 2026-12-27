"""Reuse four verifier inputs across Q6_K gates and their ordered stream mix."""

from . import build_proof
from .build_decode_rows import MV
from .build_fusion_v5 import HEADER, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "verifyGateFold")
PATTERN = """
    { GGML_METAL_FUSION_MP_VERIFY_GATE,
      { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE },
      {}, true, mp_verify_gate_check },
"""


def verifier_check(table):
    """Retain the original reshape, no-extra-consumers and alias checks."""
    start = table.index("static bool mp_gate_check(")
    original = table[start:table.index("\n}", start)+2]
    begin = original.index("        b->ne[0]%256")
    end = original.index("        // A reshape", begin)
    check = original[:begin] + """        b->ne[0] != 256 || b->ne[1] != 4 || !ggml_is_contiguous(b) ||
        w->ne[0] != 256 || w->ne[1] < 256 || w->ne[1] > 1048576 ||
        w->nb[1] != ggml_type_size(GGML_TYPE_Q6_K) || w->ne[1] != mm->ne[0] ||
        !ggml_is_matrix(mm) || mm->ne[1] != 4 || !ggml_is_contiguous(mm) ||
        ggml_prec_get_src(mm,1) != GGML_PREC_UNDEFINED ||
        !ggml_is_matrix(mix) || mix->ne[0] != x->ne[0] || mix->ne[1] != 4 ||
        x->ne[3] != 1 ||
""" + original[end:]
    return replace_once(check, "mp_gate_check", "mp_verify_gate_check") + "\n"


ENCODE = r"""
        if (ctx->mp_verify_width == 4 && fusion &&
            ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_VERIFY_GATE) {
            const auto * mix = ctx->node(idx+1);
            const char * name = "kernel_mp_verify_gate";
            auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, name);
            if (!pipeline.pipeline) pipeline = ggml_metal_library_compile_pipeline(ctx->lib,name,name,nullptr);
            if (pipeline.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 64) {
                uint32_t width = uint32_t(mix->ne[0]);
                float scale = ggml_get_op_params_f32(mix,0);
                auto enc = ctx->enc;
                ggml_metal_encoder_set_pipeline(enc,pipeline);
                ggml_metal_encoder_set_bytes(enc,&width,sizeof(width),0);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[0]),1);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[1]),2);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(mix->src[0]),3);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(mix),4);
                ggml_metal_encoder_set_bytes(enc,&scale,sizeof(scale),5);
                ggml_metal_encoder_dispatch_threadgroups(enc,width/4,1,1,32,2,1);
                if (std::getenv("MP_TRACE_VERIFY"))
                    std::fprintf(stderr,"MP_VERIFY_GATE %u 4\n",width);
                ctx->count_fusions(fusion);
                return 2;
            }
        }
"""

START = """
// A SIMD group owns two adjacent features for all four streams. Gather
// the four token vectors once and keep their lane assignment fixed.
kernel void kernel_mp_verify_gate(
        constant uint & width,
        device const block_q6_K * weights,
        device const float * yy,
        device const float * hidden,
        device float * dst,
        constant float & scale,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    static_assert(QK_K == 256, "Expected single-block Q6_K");
    constexpr int nr0 = 2;
    constexpr uint pitch = 256;
    constexpr int i = 0;
    const ushort side = tiisg%2;
    const uint first = tgpig.x*4 + sgitg*2;
"""
STREAM = """
    float mixed[nr0] = {};
    for (uint h = 0; h < 4; ++h) {
        device const block_q6_K * x = weights + h*width + first;
        float2 sumf[nr0] = {};
"""
FINISH = """            if (tiisg < 4) {
                const float g = 1.0f/(1.0f + exp(-total[tiisg]));
                const float xv = hidden[(4u*tiisg+h)*width+first+row];
                mixed[row] = fma(xv, g, mixed[row]);
            }
        }
    }
    if (tiisg < 4) {
        FOR_UNROLL (short row = 0; row < nr0; ++row)
            dst[tiisg*width+first+row] = scale*mixed[row];
    }
}
"""


def kernel(shader):
    # Preserve the pinned pair loads, quantized products and even-lane
    # reduction. Replace the gate write with its sole gated HC_PRE reader.
    start = shader.index("void kernel_mul_mv_q6_K_f32_tokens_halves_impl(")
    body = shader[start:shader.index("\n}", start)]
    if "const ushort side = tiisg%2;" not in body or "const short ix  = 0;" not in body:
        raise ValueError("Unexpected short Q6_K reduction")
    masks = body[body.index("    constexpr uint8_t kmask1"):body.index("    const int nb =")]
    lanes = body[body.index("    float2 yl[16]"):body.index("    for (int i = ix;")]
    lanes = replace_once(lanes, "    const short ix  = 0;\n", "")
    block = body[body.index("        device const uint8_t * q1"):body.index("    device float * dst_f32")]
    a = block.index("        device const float * y =")
    b = block.index("        for (short row = 0;", a)
    load = block[a:b]
    products = (block[:a] + block[b:block.rindex("\n    }")]).replace("args.nb01", "sizeof(block_q6_K)")
    reduce = body[body.index("    for (int row = 0;"):body.index("        if (tiisg == 0)")]
    if "simd_sum(tiisg%2 ? float4(0.f) : lanes)" not in reduce:
        raise ValueError("Unexpected token pair ordering")
    code = START + masks + lanes + load + STREAM + products + "\n" + reduce + FINISH
    if "args." in code or "FC_mul_mv" in code:
        raise ValueError("Unbound Q6_K layout")
    return code


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    anchor = "    GGML_METAL_FUSION_MP_GATE,"
    src[HEADER] = replace_once(src[HEADER], anchor, anchor + "\n    GGML_METAL_FUSION_MP_VERIFY_GATE,")
    anchor = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(src[TABLE], anchor, verifier_check(src[TABLE]) + anchor + PATTERN)
    anchor = "        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_GATE) {"
    src[HOST] = replace_once(src[HOST], anchor, ENCODE + anchor)
    src[MV] += kernel(src[MV])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
