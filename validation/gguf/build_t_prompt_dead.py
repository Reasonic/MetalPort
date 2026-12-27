"""Exact: do not compute what nobody reads.

After every prompt chunk and every check, the draft head replays the kept tokens with no output rows. Only its
cache writes matter then, but the graph still holds attention, stream mixing and the expert layer of all tokens,
and selects zero rows of the result. Here the Metal backend leaves such nodes out.
A node counts as needed if it writes into a cache, is marked as output, has a reader outside this graph, has no
reader at all, or if a needed node reads it. Only small graphs that contain an empty selection are examined.
"""
from . import build_t_prompt_more as more
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

HASHES = more.HASHES
PARENTS = {"deadAll": "moreAll"}
MODES = tuple(m + a for m in PARENTS for a in ("", "Audit"))

CODE = r"""
// Marks the nodes whose results reach nothing. Empty if there are none.
static std::vector<char> mp_dead_nodes(const ggml_cgraph * gf) {
    const int n = gf->n_nodes;
    @LOOK@
    if (n > 1024) return {};
    bool cut = false;
    for (int i = 0; i < n && !cut; ++i) cut = gf->nodes[i]->op == GGML_OP_GET_ROWS && ggml_is_empty(gf->nodes[i]);
    if (!cut) return {};
    std::unordered_map<const ggml_tensor *, int> at;
    for (int i = 0; i < n; ++i) at[gf->nodes[i]] = i;
    std::vector<int> readers(n, 0);
    for (int i = 0; i < n; ++i) for (const auto * s : gf->nodes[i]->src) if (s) {
        const auto it = at.find(s);
        if (it != at.end()) ++readers[it->second];
    }
    std::vector<char> needed(n, 0), dead(n, 0);
    for (int i = n - 1; i >= 0; --i) {
        const auto * t = gf->nodes[i];
        const bool work = !ggml_op_is_empty(t->op);
        const bool live = !ggml_is_empty(t) && (needed[i] || (t->flags & GGML_TENSOR_FLAG_OUTPUT) || (work && t->view_src) ||
            readers[i] == 0 || readers[i] != ggml_node_get_use_count(gf, i));
        if (!live) { dead[i] = work && !ggml_is_empty(t); continue; }
        const auto need = [&](const ggml_tensor * s) { const auto it = at.find(s); if (it != at.end()) needed[it->second] = 1; };
        for (const auto * s : t->src) if (s) need(s);
        if (t->view_src) need(t->view_src);
    }
    @TRACE@
    return dead;
}
"""
TRACE = r"""{
        int left = 0, gone = 0;
        for (int i = 0; i < n; ++i) { gone += dead[i]; left += !dead[i] && !ggml_op_is_empty(gf->nodes[i]->op) && !ggml_is_empty(gf->nodes[i]); }
        std::fprintf(stderr, "MPTRACE DEAD %d of %d\n", gone, gone + left);
    }"""


LOOK = r"""{
        int empty = 0;
        for (int i = 0; i < n; ++i) empty += ggml_is_empty(gf->nodes[i]);
        const auto * a = gf->nodes[0], * b = gf->nodes[n - 1];
        std::fprintf(stderr, "MPTRACE GRAPH %d empty %d first %s %s last %s %s %dx%d\n", n, empty, ggml_op_desc(a), a->name, ggml_op_desc(b), b->name, int(b->ne[0]), int(b->ne[1]));
    }"""


def apply(src, audit=False):
    host = src[HOST]
    mark = "struct ggml_metal_op {"
    host = replace_once(host, mark, CODE.replace("@TRACE@", TRACE if audit else "").replace("@LOOK@", LOOK if audit else "") + mark)
    host = replace_once(host, """        for (int i = idx_start; i < idx_end; i++) {
            if (!ggml_op_is_empty(gf->nodes[i]->op) && !ggml_is_empty(gf->nodes[i])) {""", """        const auto mp_dead = mp_dead_nodes(gf);
        for (int i = idx_start; i < idx_end; i++) {
            if (!ggml_op_is_empty(gf->nodes[i]->op) && !ggml_is_empty(gf->nodes[i]) && (mp_dead.empty() || !mp_dead[i])) {""")
    if "#include <unordered_map>" not in host:
        host = "#include <unordered_map>\n" + host
    src[HOST] = host
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit, name = mode.endswith("Audit"), mode.removesuffix("Audit")
    return apply(more.patch_sources(raw, PARENTS[name] + ("Audit" if audit else "")), audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
