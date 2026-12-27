"""Start useful GPU work during CPU encoding of a narrow projection graph."""

from . import build_neighbor_plan
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT
from .build_short_q6 import HASHES

MODES = ("control", "np2launch", "np2launchTail")
LOOP = """                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {
                    i1 += ggml_metal_fusion_max(gf, i1);
                }"""

# Stop the first command buffer only after a substantial narrow product.
# Keep the ordinary fusion boundaries. No GPU reads, dynamic memory or extra
# traversal of the graph. Avoid splitting off fewer than 32 trailing nodes.
START = """                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {
                    const int before = i1;
                    i1 += ggml_metal_fusion_max(gf, i1);
                    if (i0 == 0 && before < 64 && gf->n_nodes - i1 >= 32) {
                        const struct ggml_tensor * t = gf->nodes[before];
                        if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
                            t->src[1]->ne[1] >= 1 && t->src[1]->ne[1] <= 8 &&
                            ggml_nbytes(t->src[0]) >= 1024u*1024u) {
                            break;
                        }
                    }
                }"""


def apply(src, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    code = src[CONTEXT]
    if code.count("if (n_cb == 1 && ctx->abort_callback == NULL && !use_capture)") != 1:
        raise ValueError("Unexpected Metal submission guards")
    loop = START
    if mode == "np2launchTail":
        # Large graphs retain the measured 48-node start, while short graphs
        # launch after a projection. Keep the existing 256-node limit later.
        loop = replace_once(loop, "i0 + n_nodes_chunk",
                            "i0 + (i0 == 0 && gf->n_nodes > n_nodes_chunk ? 48 : n_nodes_chunk)")
        loop = replace_once(loop, "i0 == 0 && before < 64",
                            "i0 == 0 && gf->n_nodes <= n_nodes_chunk && before < 64")
    src[CONTEXT] = replace_once(code, LOOP, loop)
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return apply(build_neighbor_plan.patch_sources(raw, "neighborPlan2"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
