"""Build isolated llama.cpp b13044 Metal prompt-processing experiments."""

from pathlib import Path
from textwrap import indent

from .build_moe import build_variants, replace_once

CONTEXT = "ggml-metal-context.m"
HASHES = {
    CONTEXT: "f536c300061e78f6861b7146ca05bc1adf394af17259f8866b67dd6a3e6d6738",
}

# Split only diagnostic graphs. Never split across a potential fusion boundary.
GROUPS = """
static const char * mp_group(struct ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_MUL_MAT:
        case GGML_OP_LIGHTNING_INDEXER:
        case GGML_OP_TOP_K:
        case GGML_OP_TOP_K_MASK:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_SSM_CONV:
            return ggml_op_name(node->op);
        default: return "other";
    }
}
"""

SPLIT = """
                const char * group = mp_group(gf->nodes[i0]);
                if (sample) {
                    i1 = i0 + ggml_metal_fusion_max(gf, i0);
                    while (i1 < gf->n_nodes && !strcmp(group, mp_group(gf->nodes[i1]))) {
                        i1 += ggml_metal_fusion_max(gf, i1);
                    }
                    i1 = MIN(i1, gf->n_nodes);
                }
"""

TIMING = r"""
                if (sample) {
                    const int sample_id = graph_id;
                    [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> done) {
                        fprintf(stderr, "MPGPU %d %s %.6f\n", sample_id, group,
                            (done.GPUEndTime - done.GPUStartTime)*1e3);
                    }];
                }
"""


def instrument(source):
    entry = "enum ggml_status ggml_metal_graph_compute("
    source = replace_once(source, entry, GROUPS + entry)
    source = replace_once(
        source,
        "const int n_nodes_chunk = 256;",
        """const int n_nodes_chunk = 256;
            static int graph_id = 0;
            if (gf->n_nodes > 4000) { ++graph_id; }
            const bool sample = gf->n_nodes > 4000 && graph_id <= 16 && graph_id % 4 == 0;""",
    )
    end = "i1 = MIN(i1, gf->n_nodes);"
    source = replace_once(source, end, end + SPLIT)
    commit = "[cmd_buf commit];\n\n                // checked and released"
    return replace_once(source, commit, TIMING + "                " + commit)


HOST = "ggml-metal-ops.cpp"
VEC = "kernels/fa_vec_common.metal"
HASHES[HOST] = "e904dea7c10472127f3be8cefca5301a6e2a62410bfb48d00c8da7de6d2118c8"
HASHES[VEC] = "db26376ba4f14e8cd2a07cf714e8b253e9047a27126992ca4c529674d0050cd7"


def grouped_heads(sources):
    """Use the independent query accumulators for heads sharing one sparse row."""
    host = sources[HOST]
    marker = "// fall back to baseline (Q=1)"
    host = replace_once(
        host,
        marker,
        f"""
        // Select a full group within one KV head and a single shared mask.
        constexpr int mp_width = 4;
        if (use_sparse && ne01 > 32 && ne01 <= 65535 && ne02 <= 65535 &&
                ne32 == 1 && !has_bias && !has_sinks && !has_scap &&
                ne00 == 256 && ne20 == 256 && kv_type == GGML_TYPE_F16 &&
                ne12 > 0 && ne12 == ne22 && ne02 % (ne12 * mp_width) == 0 && cfg.NE == 1) {{
            nqptg = mp_width;
        }}
        {marker}""",
    )
    dispatch = (
        "(ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);"
    )
    site = "ggml_metal_encoder_dispatch_threadgroups(enc, " + dispatch
    start = host.index("// using 1 workgroup -> write the result directly into dst")
    pos = host.index(site, start)
    sources[HOST] = (
        host[:pos]
        + """if (use_sparse && nqptg > 1) {
                ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02/nqptg, ne03, 32, nsg, 1);
            } else {
                """
        + site
        + """
            }"""
        + host[pos + len(site) :]
    )
    shader = sources[VEC]
    shader = replace_once(
        shader,
        "const ushort iq2 = tgpig[1];",
        """const bool mp_heads = FC_flash_attn_ext_vec_has_sparse && Q > 1;
    const ushort iq2 = tgpig[1]*(mp_heads ? Q : 1);""",
    )
    # The upstream cooperative merge still reduces the same four SIMD groups.
    # Only the sparse query load, private accumulation and output addressing change.
    for old, new in (
        ("iq1*Q*args.nb01", "iq1*(mp_heads ? 1 : Q)*args.nb01"),
        ("iq1*Q*args.nb31", "iq1*(mp_heads ? 1 : Q)*args.nb31"),
        (
            "// load Q query rows to shared memory\n    {",
            "// Grouped queries load directly into registers.\n    if (!mp_heads) {",
        ),
        (
            "// the sparse path requires Q == 1 (enforced by the host)",
            "// All heads in the group share this mask and KV row list.",
        ),
        ("iq2 + iq1_q*args.ne1", "iq2 + (mp_heads ? qq : 0) + iq1_q*args.ne1"),
        (
            "const int iq1_q = iq1*Q + qq;\n            if (iq1_q >=",
            "const int iq1_q = mp_heads ? iq1 : iq1*Q + qq;\n            if (iq1_q >=",
        ),
    ):
        shader = replace_once(shader, old, new)
    code = Path(__file__).with_name("sparse_heads.metal").read_text()
    start = shader.index("        // loop over the KV cache")
    end = shader.index("        if (FC_flash_attn_ext_vec_has_sinks", start)
    sources[VEC] = (
        shader[:start]
        + "        if (mp_heads) {\n"
        + indent(code, "            ")
        + "        } else {\n"
        + indent(shader[start:end], "    ")
        + "        }\n"
        + shader[end:]
    )


def patch_sources(original, mode):
    sources = original.copy()
    if mode == "profile":
        sources[CONTEXT] = instrument(sources[CONTEXT])
    elif mode == "grouped":
        grouped_heads(sources)
    elif mode != "stock":
        raise ValueError(mode)
    return sources


if __name__ == "__main__":
    build_variants(("stock", "profile", "grouped"), HASHES, patch_sources)
