"""Recover exact command boundaries by checking only a suffix of each chunk."""
from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT
from .build_fusion_v5 import TABLE, HEADER
from .build_short_q6 import HASHES

MODES = ("control", "boundaryProof")
FUNCTION = """
// Only the first 64 start positions can affect early projection submission.
// After that, the greedy walk crosses the start of the suffix at one of M
// positions. Compute all possible exits backwards and skip the prefix only
// when every start leads to the same command boundary.
static int mp_boundary_exit(const struct ggml_cgraph * gf, int start, int goal) {
    if (goal == gf->n_nodes) return goal;
    enum { M = GGML_METAL_FUSION_MAX, WINDOW = 2*M };
    if (goal - start <= WINDOW) return start;
    const int base = goal - WINDOW;
    int exits[WINDOW];
    for (int j = WINDOW - 1; j >= 0; --j) {
        const int next = j + ggml_metal_fusion_max(gf, base + j);
        exits[j] = next >= WINDOW ? base + next : exits[next];
    }
    for (int j = 1; j < M; ++j)
        if (exits[j] != exits[0]) return start;
    return exits[0];
}
"""
ANCHOR = "                int i1 = i0;\n                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {"
INIT = """                int i1 = i0;
                const int goal = MIN(i0 + n_nodes_chunk, gf->n_nodes);
                bool checked = false;
                while (i1 < goal) {
                    if (!checked && (i0 != 0 || i1 >= 64)) {
                        checked = true;
                        i1 = mp_boundary_exit(gf, i1, goal);
                        if (i1 >= goal) break;
                    }"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    if "#define GGML_METAL_FUSION_MAX 16" not in src[HEADER] or (
        "return std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);" not in src[TABLE]
    ):
        raise ValueError("Missing structural span bound")
    c = src[CONTEXT]
    if "if (i0 == 0 && before < 64 && gf->n_nodes - i1 >= 32)" not in c:
        raise ValueError("Unexpected submission policy")
    marker = "struct ggml_metal_command_buffer {"
    src[CONTEXT] = replace_once(replace_once(c, marker, FUNCTION + marker), ANCHOR, INIT)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
