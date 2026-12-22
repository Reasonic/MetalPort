"""Sample prefill, proposal, and verification graphs on the isolated MTP server."""

from .build_draft_rows import HASHES, patch_sources as draft
from .build_moe import build_variants
from .build_prefill import CONTEXT
from .trace_prefill import packed, patch_sources as diagnostic
from .build_fusion_v5 import HEADER, TABLE


SELECT = r"""
            static int serial = 0;
            static int seen[5] = {};
            const int graph_id = ++serial;
            int width = 0, outputs = 0;
            bool head = false;
            for (int j = 0; j < gf->n_nodes; ++j) {
                const struct ggml_tensor * t = gf->nodes[j];
                if (!strncmp(t->name, "mtp_eh_proj-", 12)) head = true;
                if (!strcmp(t->name, "result_output")) outputs = (int)t->ne[1];
                if (t->op == GGML_OP_MUL_MAT && t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1 &&
                    t->src[0]->ne[0] >= 512) width = MAX(width, (int)t->src[1]->ne[1]);
            }
            const int kind = head ? (width >= 256 ? 1 : width == 1 ? 2 : 0)
                                  : gf->n_nodes > 4000 ? (width >= 256 ? 3 :
                                        outputs >= 2 && outputs <= 8 ? 4 : 0) : 0;
            const int index = ++seen[kind];
            const bool sample = kind && (index == 2 || index == 4 || index == 6 || index == 8);
            const bool audit = false;
            if (sample) fprintf(stderr, "MPPHASE %d %d %d %d %d\n",
                                graph_id, kind, width, outputs, gf->n_nodes);
"""


def patch_sources(raw, mode):
    if mode != "sample":
        raise ValueError(mode)
    src = draft(raw, "draft")
    aux = diagnostic(raw, "trace")
    # Use only the trace helper and encoder. Preserve the verifier's changes
    # to the host dispatch and Metal arguments.
    base = packed.patch_sources(raw, "packed")
    for name in (HEADER, TABLE, CONTEXT):
        if src[name] != base[name]:
            raise ValueError(f"Unexpected changes to {name}")
        src[name] = aux[name]
    context = aux[CONTEXT]
    a = context.index("            static int graph_id = 0;")
    b = context.index("            for (int i0 = 0;", a)
    src[CONTEXT] = (
        context[:a]
        + SELECT
        + """
            int legacy_end = 0;
            const char * legacy_group = NULL;
"""
        + context[b:]
    )
    return src


if __name__ == "__main__":
    build_variants(("sample",), HASHES, patch_sources)
