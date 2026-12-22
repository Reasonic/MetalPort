"""Build b13044 controls and a shared-routing expert projection backend."""

from pathlib import Path
from . import build_matrix_v6 as previous
from .build_fusion_v5 import TABLE, HEADER
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT, HOST, instrument
from .build_prefill_v2 import MATMUL

COMMON = "kernels/common.h"
HASHES = {
    **previous.HASHES,
    COMMON: "ee670994ed3636f832f81f66ef01ced25a9a1de0d7bafc360da2e6fa84db9379",
}


def iq4_pairs(common):
    """Expand the pinned nonlinear codebook to a byte-indexed 512-byte table."""
    values = common.split("kvalues_iq4nl_f[16] = {", 1)[1].split("}", 1)[0]
    levels = [int(token.strip().removesuffix(".f")) for token in values.split(",")]
    if len(levels) != 16 or any(x < -128 or x > 127 for x in levels):
        raise ValueError("Invalid IQ4_XS codebook")
    entries = [f"char2({lo},{hi})" for hi in levels for lo in levels]
    return (
        "constexpr constant static char2 mp_iq4_pairs[256] = {"
        + ",".join(entries)
        + "};\n"
    )


CHECK = r"""
static bool mp_expert_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    const auto * gate = nodes[0];
    const auto * up = nodes[1];
    const auto * out = nodes[2];
    const auto * w = gate->src[0];
    const auto * u = up->src[0];
    const auto * x = gate->src[1];
    const auto * ids = gate->src[2];
    if (out->src[0] != gate || out->src[1] != up ||
        ggml_get_op_params_i32(out, 0) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(out, 1) ||
        x != up->src[1] || ids != up->src[2] || !ggml_are_same_shape(w, u) ||
        (w->type != GGML_TYPE_IQ4_XS && w->type != GGML_TYPE_Q4_K) || u->type != w->type ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(u) ||
        w->ne[0] < 512 || w->ne[0]%256 || w->ne[3] != 1 ||
        x->type != GGML_TYPE_F32 || x->nb[0] != 4 || (x->nb[1] | x->nb[2])%16 ||
        ids->type != GGML_TYPE_I32 || ids->nb[0] != 4 || ids->nb[1]%4 || !ggml_is_matrix(ids) ||
        !ggml_are_same_shape(gate, out) || !ggml_are_same_shape(up, out) ||
        !ggml_is_contiguous(out) || out->type != GGML_TYPE_F32 ||
        out->ne[0] != w->ne[1] || out->ne[1] != ids->ne[0] || out->ne[2] != ids->ne[1] ||
        x->ne[0] != w->ne[0] || x->ne[2] != ids->ne[1] || x->ne[3] != 1 ||
        ggml_prec_get_src(gate, 1) != GGML_PREC_UNDEFINED || ggml_prec_get_src(up, 1) != GGML_PREC_UNDEFINED ||
        ggml_get_src_scale(gate, 0) || ggml_get_src_scale(gate, 1) ||
        ggml_get_src_scale(up, 0) || ggml_get_src_scale(up, 1)) return false;
    if (mode == GGML_METAL_FUSION_FULL) {
        if (ids->ne[1] < 256 || ggml_nelements(ids) > INT32_MAX || uintptr_t(x->data)%16 || uintptr_t(u->data)%4 ||
            uintptr_t(w->data)%4 || uintptr_t(ids->data)%4 || uintptr_t(out->data)%4 ||
            !ggml_is_contiguous(gate)) return false;
        for (const auto * t : {x, ids, w, u}) {
            if (mp_overlaps(t, out)) return false;
        }
    }
    const ggml_op ops[] = {GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU};
    return ggml_can_fuse_subgraph_ext(gf, indices + idx, 3, ops, indices + idx + 2, 1);
}
"""
SELECT = """
        const ggml_metal_fusion * pair = nullptr;
        if (wide && ctx->use_fusion()) {
            int n = 1;
            const auto * candidate = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
            if (candidate && ggml_metal_fusion_get_id(candidate) == GGML_METAL_FUSION_MP_EXPERT) {
                // The gate owns the routing scratch allocated just past its data.
                // Redirect only the zero pass and the final store to the GLU result.
                pair = candidate;
                bid_dst = ggml_metal_get_buffer_id(ctx->node(idx+2));
            }
        }
"""
PIPELINE = """
            auto pipeline = [&]() {
                if (!pair) return ggml_metal_library_get_pipeline_mul_mm_id(lib, op);
                const char * name = op->src[0]->type == GGML_TYPE_IQ4_XS ?
                        "kernel_mp_expert_pair_iq4" : "kernel_mp_expert_pair_q4";
                auto p = ggml_metal_library_get_pipeline(lib, name);
                if (!p.pipeline) p = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
                return p;
            }();
"""
PAIR = """
            if (pair) {
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+1)->src[0]), 6);
                ggml_metal_encoder_dispatch_threadgroups(enc, max_tiles, (ne01+31)/32, 1, 128, 1, 1);
                ctx->count_fusions(pair);
                return 3;
            }
"""


def apply(s):
    a = "    GGML_METAL_FUSION_NONE = 0,"
    s[HEADER] = replace_once(s[HEADER], a, a + "\n    GGML_METAL_FUSION_MP_EXPERT,")
    a = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    s[TABLE] = replace_once(
        s[TABLE],
        a,
        CHECK
        + a
        + """
    { GGML_METAL_FUSION_MP_EXPERT, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU },
      {}, true, mp_expert_check },""",
    )
    a = "#endif // GGML_METAL_HAS_TENSOR"
    s[MATMUL] = replace_once(
        s[MATMUL],
        a,
        iq4_pairs(s[COMMON])
        + Path(__file__).with_name("expert_pair.metal").read_text()
        + a,
    )
    a = "        const int32_t tile_width = wide ? 64 : 32;"
    host = replace_once(s[HOST], a, a + SELECT)
    host = replace_once(
        host,
        "            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id(lib, op);",
        PIPELINE,
    )
    a = "            const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(op);"
    s[HOST] = replace_once(host, a, a + PAIR)


def patch_sources(raw, mode):
    if mode not in ("matrix", "pair", "diagnostic"):
        raise ValueError(mode)
    s = previous.patch_sources(raw, "matrix")
    if mode != "matrix":
        apply(s)
    if mode == "diagnostic":
        s[CONTEXT] = instrument(s[CONTEXT])
        marker = "ctx->count_fusions(pair);"
        s[HOST] = replace_once(
            s[HOST], marker, marker + r' fprintf(stderr, "MPPAIR %d %d\n", ne21, ne01);'
        )
    return s


if __name__ == "__main__":
    build_variants(("matrix", "pair", "diagnostic"), HASHES, patch_sources)
