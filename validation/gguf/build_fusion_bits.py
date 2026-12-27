"""Match all fusion sequences in parallel with one bit per registered pattern."""
from . import build_proof
from .build_fusion_v5 import TABLE
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

MODES = ("control", "fusionBits")
INDEX = """
struct mp_fusion_index {
    uint64_t masks[GGML_METAL_FUSION_MAX][GGML_OP_COUNT] = {};
    uint64_t terminal[GGML_METAL_FUSION_MAX] = {};
    mp_fusion_index() {
        GGML_ASSERT(ggml_metal_fusions.size() <= 64);
        for (size_t id = 0; id < ggml_metal_fusions.size(); ++id) {
            const auto & ops = ggml_metal_fusions[id].ops;
            if (ops.size() < 2) continue;
            GGML_ASSERT(ops.size() <= GGML_METAL_FUSION_MAX);
            const uint64_t bit = uint64_t(1) << id;
            for (size_t j = 0; j < ops.size(); ++j) {
                GGML_ASSERT(unsigned(ops[j]) < GGML_OP_COUNT);
                masks[j][ops[j]] |= bit;
            }
            terminal[ops.size()-1] |= bit;
        }
    }
    uint64_t match(const ggml_cgraph * gf, const int * ids, int n, const ggml_tensor ** nodes) const {
        uint64_t possible = ~uint64_t(0), complete = 0;
        for (int j = 0; j < n && j < GGML_METAL_FUSION_MAX && possible; ++j) {
            nodes[j] = gf->nodes[ids[j]];
            const unsigned op = unsigned(nodes[j]->op);
            if (op >= GGML_OP_COUNT) break;
            possible &= masks[j][op];
            complete |= possible & terminal[j];
            possible &= ~terminal[j];
        }
        return complete;
    }
};

"""
MATCH = """    static const mp_fusion_index lookup;
    const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];
    uint64_t hits = lookup.match(gf, node_idxs + idx, n_idxs - idx, nodes);
    while (hits) {
        const auto & fusion = ggml_metal_fusions[__builtin_ctzll(hits)];
        hits &= hits - 1;
        const int n_ops = (int) fusion.ops.size();
        if (n_ops <= best) continue;
        bool ok = true;
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    table = src[TABLE]
    declaration = "const ggml_metal_fusion * ggml_metal_fusion_next("
    a = table.index("    for (const ggml_metal_fusion & fusion : ggml_metal_fusions)", table.index(declaration))
    b = table.index("        if (!fusion.unsafe)", a)
    registry = table.split("static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {")[1].split("\n};")[0]
    if registry.count("GGML_METAL_FUSION_") != 48 or "nodes[j]->op != fusion.ops[j]" not in table[a:b]:
        raise ValueError("Unexpected pinned fusion registry")
    src[TABLE] = replace_once(table[:a] + MATCH + table[b:], declaration, INDEX + declaration)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
