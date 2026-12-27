"""Keeps the new node order (moreOrder, fewViews, fewPack) for the target model it was proven on, Qwen4.

A new order can make two nodes neighbours that llama.cpp's own folds then join, for example a norm with its weight and the addition
after it. The joint kernel rounds differently. That happened in Muse-Glimmer-30B, whose graph also has more than 1,000 nodes.
Now a graph gets the new order only if it holds hyper connections and gated delta nets. Every other graph keeps llama.cpp's order.
moreRange (two ranges that only touch do not conflict) also changes the order, so graphs with neither operation get the old comparison.
Modes: the five of build_t_decode_fixed2, each with this guard. Nothing else changes, and for Qwen4 the order is the same as before.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_fixed2 as fixed
from .build_moe import build_variants, replace_once

FIXED_SHA = "93c72f47a3f5"
COMMON = "ggml-metal-common.cpp"
HASHES, MODES = fixed.HASHES, fixed.MODES
if hashlib.sha256(Path(fixed.__file__).read_bytes()).hexdigest()[:12] != FIXED_SHA:
    raise ImportError("The corrected freeze changed")


def guard(text):
    text = replace_once(text, "        if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {", "        if (mr.p0 < cmp.p1 && (mr.p1 > cmp.p0 || (mp_touch && mr.p1 == cmp.p0))) {")
    text = replace_once(text, "struct ggml_mem_ranges {\n", "// Set while the graph of another model is ordered: ranges that touch then count as a conflict, as in llama.cpp.\nstatic thread_local bool mp_touch = false;\n\nstruct ggml_mem_ranges {\n")
    text = replace_once(text, "static std::vector<int> ggml_metal_graph_optimize_reorder(const std::vector<node_info> & nodes) {\n", """\
// The new order is proven for Qwen4 only: hyper connections and gated delta nets in one graph.
struct mp_known {
    bool hyper = false, delta = false;
    void see(const ggml_tensor * t) { hyper = hyper || t->op == GGML_OP_DSV4_HC_PRE; delta = delta || t->op == GGML_OP_GATED_DELTA_NET; }
    bool yes() const { return hyper && delta; }
};

static std::vector<int> ggml_metal_graph_optimize_reorder(const std::vector<node_info> & nodes) {
""")
    text = replace_once(text, "    bool mp_few = mp_count >= 1000;\n", """\
    mp_known known;
    for (const auto & n : nodes) { known.see(n.node); for (const auto * t : n.fused) known.see(t); }
    bool mp_few = mp_count >= 1000 && known.yes();
""")
    text = replace_once(text, "    const auto order = ggml_metal_graph_optimize_reorder(nodes);\n", "    const auto order = ggml_metal_graph_optimize_reorder(nodes);\n    mp_touch = false;\n")
    return replace_once(text, "    bool mp_small = n >= 1000;\n", """\
    mp_known known;
    for (int i = 0; i < n; ++i) known.see(gf->nodes[i]);
    bool mp_small = n >= 1000 && known.yes();
    mp_touch = !known.hyper && !known.delta;
""")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = fixed.patch_sources(raw, mode)
    src[COMMON] = guard(src[COMMON])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
