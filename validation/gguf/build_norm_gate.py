"""Try a single-pass FP32 RMS, gamma and sigmoid product on 128-wide heads."""

from collections import Counter

from . import build_long_gate
from .build_fusion_v5 import HEADER, TABLE, NORM
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "normGateAudit", "normGate")

# Keep graph planning unchanged. The two branches meet only at the final MUL,
# so require all four nodes to be private to this encoder span apart from dst.
CHECK = r"""
static bool mp_norm_gate_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    if (mode != GGML_METAL_FUSION_FULL) return false;
    const auto * norm = nodes[0];
    const auto * scaled = nodes[1];
    const auto * sig = nodes[2];
    const auto * out = nodes[3];
    const auto * x = norm->src[0];
    const auto * gamma = scaled->src[1];
    const auto * z = sig->src[0];
    if (!x || !gamma || !z || scaled->src[0] != norm ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        out->src[0] != scaled || out->src[1] != sig ||
        z == norm || z == scaled || gamma == norm ||
        out->ne[0] != 128 || out->ne[1] < 1 || out->ne[2] < 256 || out->ne[3] != 1 ||
        ggml_nelements(out) > INT32_MAX || gamma->ne[0] != 128 || ggml_nrows(gamma) != 1 ||
        z->nb[0] != sizeof(float) || z->nb[1] != 128*sizeof(float) ||
        z->nb[2] < size_t(out->ne[1])*128*sizeof(float) || z->nb[2]%16 ||
        z->nb[2]/16 > INT32_MAX) return false;
    for (const auto * t : {x, gamma, z, norm, scaled, sig, out}) {
        if (t->type != GGML_TYPE_F32 || !t->data || uintptr_t(t->data)%16 ||
            (t != z && !ggml_is_contiguous(t)) ||
            (t != gamma && !ggml_are_same_shape(out, t))) return false;
    }
    if (mp_overlaps(gamma, out) || mp_overlaps(z, out) || mp_overlaps(x, out)) return false;
    const ggml_op ops[] = {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL};
    return ggml_can_fuse_subgraph_ext(gf, indices+idx, 4, ops, indices+idx+3, 1);
}
"""

PATTERN = """
    { GGML_METAL_FUSION_MP_NORM_GATE,
      { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL },
      {}, true, mp_norm_gate_check },
"""

HOST_CODE = r"""
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_NORM_GATE) {
            auto * gamma = ctx->node(idx+1)->src[1];
            auto * gate = ctx->node(idx+2)->src[0];
            auto * out = ctx->node(idx+3);
            uint32_t layout[2] = { uint32_t(ne01)*32, uint32_t(gate->nb[2]/16) };
            const char * name = "kernel_mp_norm_gate128";
            auto p = ggml_metal_library_get_pipeline(lib, name);
            if (!p.pipeline) p = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            ggml_metal_encoder_set_pipeline(enc, p);
            ggml_metal_encoder_set_bytes(enc, &eps, sizeof(eps), 0);
            ggml_metal_encoder_set_bytes(enc, layout, sizeof(layout), 1);
            ggml_metal_encoder_set_buffer(enc, bid_src0, 2);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(gamma), 3);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(gate), 4);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 5);
            ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, 1, 32, 1, 1);
            ctx->count_fusions(fusion);
            return 4;
        }
"""

AUDIT = r"""
        if (op->op == GGML_OP_RMS_NORM && ne00 == 128 && ne02 >= 256 && ne03 == 1) {
            const bool match = fusion &&
                ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_NORM_GATE;
            std::fprintf(stderr, "MPTRACE NORMGATE %d %d %d\n", int(ne01), int(ne02), int(match));
        }
"""

# One 32-lane SIMD group per 128-element row. Preserve b13044's two sums
# (only lane zero contributes to the second), epsilon and FP32 products.
SHADER = r"""
kernel void kernel_mp_norm_gate128(
        constant float & eps,
        constant uint2 & layout,
        device const float4 * x,
        device const float4 * gamma,
        device const float4 * gate,
        device float4 * out,
        uint2 row [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const ulong head = ulong(row.x)*32 + lane;
    const ulong pos = ulong(row.y)*layout.x + head;
    const float4 value = x[pos];
    const float4 z = gate[ulong(row.y)*layout.y + head];
    const float partial = simd_sum(dot(value, value));
    const float total = simd_sum(lane == 0 ? partial : 0.0f);
    const float inv = 1.0f/sqrt(total/128.0f + eps);
    const float4 weighted = (value*inv)*gamma[lane];
    const float4 activation = 1 / (1 + exp(-z));
    out[pos] = weighted*activation;
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "control":
        return src
    marker = "    GGML_METAL_FUSION_NONE = 0,"
    src[HEADER] = replace_once(src[HEADER], marker, marker + "\n    GGML_METAL_FUSION_MP_NORM_GATE,")
    marker = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(src[TABLE], marker, CHECK + marker + PATTERN)
    marker = "        if (fusion && (ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL ||"
    body = (AUDIT if mode == "normGateAudit" else "") + HOST_CODE
    src[HOST] = replace_once(src[HOST], marker, body + marker)
    src[NORM] += SHADER
    return src


def summary(lines):
    """Count dispatches by head count and token count. Candidates include unrelated norms."""
    counts = Counter()
    for line in lines:
        if not line.startswith("MPTRACE NORMGATE "):
            continue
        heads, tokens, hit = map(int, line.split()[2:])
        if heads <= 0 or tokens < 256 or hit not in (0, 1):
            raise ValueError("Invalid norm gate diagnostic")
        counts[heads, tokens, hit] += 1
    return [{"heads": h, "tokens": t, "norms": counts[h, t, 0] + counts[h, t, 1],
             "fused": counts[h, t, 1]} for h, t in sorted({(h, t) for h, t, _ in counts})]


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
