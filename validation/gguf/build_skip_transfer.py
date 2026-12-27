"""Write the four replay inputs directly while updating a short recurrent block."""

from . import build_proof
from .build_fusion_v5 import HEADER, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import DELTA
from .build_short_q6 import HASHES

MODES = ("control", "skipTransfer", "skipTransferAudit")

# Accept only a single encoder that already contains the entire update.
# All five cache destinations remain live. Preserve the existing state-copy
# eligibility and require each subsequent copy to read the exact GDN input.
CHECK = r"""
static bool mp_replay_store_check(const ggml_metal_fusion * f, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    if (mode != GGML_METAL_FUSION_FULL ||
        !ggml_metal_fusion_check_gdn_cache(f, nodes, gf, indices, idx, mode)) return false;
    const auto * op = nodes[0];
    for (int j=0; j<10; ++j) {
        if (!op->src[j] || !op->src[j]->data) return false;
    }
    const auto * v = op->src[2];
    const int64_t t = v->ne[2], h = v->ne[1];
    if (v->ne[0] != 128 || v->ne[3] != 1 || h < 1 || h > 65535 ||
        t < 2 || t > 8 || ggml_get_op_params_i32(op,0) != 1 ||
        ggml_get_op_params_i32(op,1) < t || ggml_get_op_params_i32(op,2) != 1 ||
        op->src[1]->ne[1] < 1 || op->src[1]->ne[1] > h) return false;
    for (int j=0; j<4; ++j) {
        const auto * x = op->src[j+1];
        const auto * copy = nodes[j+2];
        const auto * src = copy->src[0];
        const auto * dst = copy->src[1];
        if (!(copy->flags & GGML_TENSOR_FLAG_COMPUTE) || !src || !dst ||
            !dst->data || copy->data != dst->data || src->data != x->data ||
            x->type != GGML_TYPE_F32 || src->type != x->type || dst->type != x->type ||
            x->ne[0] != (j<2 ? 128 : 1) || (j>0 && x->ne[1] != h) ||
            x->ne[2] != t || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
            x->nb[1]%4 || x->nb[2]%4 || x->nb[2]/4 > INT32_MAX/8 ||
            (j>=2 && !ggml_is_contiguous(x)) || !ggml_is_contiguous(dst) ||
            !ggml_are_same_shape(x,src) || !ggml_are_same_shape(x,dst) ||
            !std::equal(x->nb, x->nb+3, src->nb) ||
            (uintptr_t(x->data) | uintptr_t(dst->data))%4 ||
            mp_overlaps(dst,op) || mp_overlaps(dst,nodes[1]->src[1])) return false;
        for (int k=0; k<10; ++k) if (mp_overlaps(dst,op->src[k])) return false;
        for (int k=0; k<j; ++k) if (mp_overlaps(dst,nodes[k+2]->src[1])) return false;
    }
    return true;
}
"""

PATTERN = """
    { GGML_METAL_FUSION_MP_REPLAY_STORE, { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY,
      GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY },
      {0,1,2,3,4}, true, mp_replay_store_check },
"""

OUTPUTS = """
        device packed_uint4 * save_k,
        device packed_uint4 * save_v,
        device uint * save_g,
        device uint * save_b,
"""

# Repeated query groups can share a key. Only the first occurrence writes it.
# A single lane per four-row group stores the matching four value components.
STORE = r"""
            if (row == 0 && i21 < uint(args.ne11)) {
                save_k[(t*args.ne11+i21)*32+tx] = packed_uint4(as_type<uint4>(kt));
            }
            if (tx == 0) {
                save_v[p*32+row/4] = *(device const packed_uint4 *)(val+t*args.ns22);
                if (row == 0) {
                    save_g[p] = ((device const uint *)g)[p];
                    save_b[p] = ((device const uint *)b)[p];
                }
            }
"""


def specialized(shader):
    # Retain the pinned replay arithmetic and the exact short-block reduction
    # order. The original entry points remain untouched for every fallback.
    a = shader.index("kernel void kernel_gated_delta_net_impl(")
    b = shader.index("        if (args.ne22 >= 1024) {", a)
    c = shader.index("        for (int t = 0; t < args.ne22; ++t) {", b)
    d = shader.index("        }\n        if (FC_gated_delta_net_rep && args.keep) return;", c)
    body = shader[a:b] + shader[c:d]
    body = replace_once(body, "kernel_gated_delta_net_impl(", "kernel_mp_replay_store(")
    marker = "        uint3 tgpig[[threadgroup_position_in_grid]],"
    body = replace_once(body, marker, OUTPUTS + marker)
    body = replace_once(body, "#define S_v FC_gated_delta_net_ne20",
                        "    constexpr short NSG = 4;\n#define S_v 128")
    body = replace_once(body, "#define G   FC_gated_delta_net_ne30", "#define G 1")
    body = replace_once(body, "#define K   FC_gated_delta_net_K", "#define K 1")
    body = body.replace("FC_gated_delta_net_rep", "true")
    marker = "            const float4 qt = *(device const packed_float4 *)(query + t*args.ns02);"
    return "\n" + replace_once(body, marker, marker + STORE) + """
    }
#undef S_v
#undef G
#undef K
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    anchor = "    GGML_METAL_FUSION_NONE = 0,"
    src[HEADER] = replace_once(src[HEADER], anchor, anchor + "\n    GGML_METAL_FUSION_MP_REPLAY_STORE,")
    anchor = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(src[TABLE], anchor, CHECK + anchor + PATTERN)
    host = src[HOST]
    start = host.index("int ggml_metal_op_gated_delta_net(")
    stop = host.index("\n}", start)
    body = replace_once(host[start:stop],
        "if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_CACHE) {",
        """const bool direct = fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_REPLAY_STORE;
        if (direct || (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_CACHE)) {""")
    body = replace_once(body, "n_fuse = 2;", """n_fuse = direct ? 6 : 2;
            if (direct) {
                const char * name = "kernel_mp_replay_store";
                auto custom = ggml_metal_library_get_pipeline(lib, name);
                if (!custom.pipeline) custom = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
                pipeline.pipeline = custom.pipeline;
            }""")
    marker = "    const int nsg = pipeline.nsg;"
    diagnostic = r"""
    if (pk && ne22 >= 2 && ne22 <= 8)
        std::fprintf(stderr, "MPTRACE REPLAYSTORE %d %d\n", ne22, n_fuse);
""" if mode == "skipTransferAudit" else ""
    body = replace_once(body, marker, diagnostic + """
    if (n_fuse == 6) {
        for (int j=2; j<6; ++j)
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+j)->src[1]), ida++);
    }
""" + marker)
    src[HOST] = host[:start] + body + host[stop:]
    src[DELTA] += specialized(src[DELTA])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
