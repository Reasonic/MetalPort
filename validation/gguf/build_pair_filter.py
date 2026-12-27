"""Reject impossible fusion prefixes before scanning the graph or the pattern list."""
from . import build_proof
from .build_fusion_v5 import TABLE
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

MODES = ("control", "pairFilter")
FILTER = """
static bool mp_possible_pair(enum ggml_op a, enum ggml_op b) {
    static const auto present = [] {
        std::vector<unsigned char> v(GGML_OP_COUNT*GGML_OP_COUNT);
        for (const auto & p : ggml_metal_fusions) {
            if (p.ops.size() >= 2) v[p.ops[0]*GGML_OP_COUNT+p.ops[1]] = 1;
        }
        return v;
    }();
    if (unsigned(a) >= GGML_OP_COUNT || unsigned(b) >= GGML_OP_COUNT) return true;
    return present[a*GGML_OP_COUNT+b] != 0;
}

"""
EARLY = """    if (idx+1 >= n_idxs || !mp_possible_pair(gf->nodes[node_idxs[idx]]->op,
                                             gf->nodes[node_idxs[idx+1]]->op)) {
        *n_out = 1;
        return nullptr;
    }
"""
PREFIX = """            if (n_idxs == 1 && !mp_possible_pair(gf->nodes[idx]->op, gf->nodes[i]->op)) {
                return 1;
            }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "pairFilter":
        s = src[TABLE]
        start = "const ggml_metal_fusion * ggml_metal_fusion_next("
        marker = "    const ggml_metal_fusion * res = nullptr;\n    int best = 1;"
        s = replace_once(s, start, FILTER + start)
        s = replace_once(s, marker, EARLY + marker)
        a = s.index("int ggml_metal_fusion_max(")
        slot = "            idxs[n_idxs++] = i;"
        src[TABLE] = s[:a] + replace_once(s[a:], slot, PREFIX + slot)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
