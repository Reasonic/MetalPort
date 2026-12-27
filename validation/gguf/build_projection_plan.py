"""Compute verification metadata once per live graph and index candidate fusions."""

from .build_moe import build_variants, replace_once
from .build_prefill import HOST, CONTEXT
from .build_fusion_v5 import TABLE
from .build_short_q6 import HASHES as BASE

HEADER = "ggml-metal-ops.h"
HASHES = {
    **BASE,
    HEADER: "03998d5b179adb1da1b0d9f285da0f82a694d1f61dea4f2a07050b21d2f6cccc",
}
MODES = ("control", "plan", "survey")

INDEX = """
    // Keep original addresses and order for priority and profiling counters.
    static const auto by_first=[] {
        std::vector<std::vector<const ggml_metal_fusion *>> groups(GGML_OP_COUNT);
        for (const auto & f: ggml_metal_fusions)
            if (!f.ops.empty()) groups[f.ops.front()].push_back(&f);
        return groups;
    }();
    for (const auto * candidate : by_first[gf->nodes[node_idxs[idx]]->op]) {
        const auto & fusion=*candidate;
"""

SURVEY = r"""
    if (std::getenv("MP_TRACE_VERIFY")) {
        std::unordered_map<const ggml_tensor *,int> seen;
        int prev=-1, total=0, shared=0, adjacent=0;
        for (int j=0;j<gf->n_nodes;j++) {
            const auto * t=gf->nodes[j];
            if (ggml_op_is_empty(t->op) || ggml_is_empty(t)) continue;
            if (t->op==GGML_OP_MUL_MAT && (t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                ++total;
                auto it=seen.find(t->src[1]);
                if (it!=seen.end()) {
                    ++shared;
                    bool pair=prev==it->second;
                    adjacent+=pair;
                    const auto * a=gf->nodes[it->second]->src[0], * b=t->src[0];
                    std::fprintf(stderr,"MPSHARE %d %s %s %lld %lld %lld %lld\n",
                        int(pair),ggml_type_name(a->type),ggml_type_name(b->type),
                        (long long)b->ne[0],(long long)a->ne[1],(long long)b->ne[1],(long long)t->ne[1]);
                }
                seen[t->src[1]]=j;
            }
            prev=j;
        }
        std::fprintf(stderr,"MPPLAN %d %d %d %d %d %d\n",gf->n_nodes,mp_verify_width,mp_draft_rows,total,shared,adjacent);
    }
"""


def apply(src, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    s = src[HOST]
    i = s.index("        // Ordinary prefill returns")
    j = s.index("        idxs.reserve(gf->n_nodes);", i)
    detect = s[i:j].replace("idx_start == 0 && ", "")
    s = (
        s[:i]
        + """        mp_verify_width=plan.width;
        mp_draft_rows=plan.draft_rows;
"""
        + s[j:]
    )
    func = (
        """
ggml_metal_projection_plan mp_plan_graph(const ggml_cgraph * gf) {
    int mp_verify_width=0, mp_draft_rows=0;
"""
        + detect
        + (SURVEY if mode == "survey" else "")
        + """
    return {mp_verify_width,mp_draft_rows};
}
"""
    )
    s = replace_once(
        s,
        "struct ggml_metal_op {",
        "#include <unordered_map>\n" + func + "\nstruct ggml_metal_op {",
    )
    s = replace_once(s, "        debug_graph);", "        debug_graph, plan);")
    s = replace_once(
        s,
        "        int  debug_graph) {",
        "        int  debug_graph, ggml_metal_projection_plan plan) {",
    )
    s = replace_once(
        s,
        "        int debug_graph) {",
        "        int debug_graph, ggml_metal_projection_plan plan) {",
    )
    src[HOST] = s
    h = replace_once(
        src[HEADER],
        "ggml_metal_op_t ggml_metal_op_init(",
        """typedef struct { int width; int draft_rows; } ggml_metal_projection_plan;
ggml_metal_projection_plan mp_plan_graph(const struct ggml_cgraph * gf);
ggml_metal_op_t ggml_metal_op_init(""",
    )
    src[HEADER] = replace_once(
        h,
        "        int  debug_graph);",
        "        int  debug_graph, ggml_metal_projection_plan plan);",
    )
    c = replace_once(
        src[CONTEXT],
        "    struct ggml_metal_fusion_info * finfo;",
        "    struct ggml_metal_fusion_info * finfo;\n    ggml_metal_projection_plan mp_plan;",
    )
    c = replace_once(
        c,
        "        ctx->gf = gf;",
        "        ctx->gf = gf;\n        ctx->mp_plan = mp_plan_graph(gf);",
    )
    if c.count("ctx->debug_graph);") != 2:
        raise ValueError("Unexpected encoder sites")
    src[CONTEXT] = c.replace("ctx->debug_graph);", "ctx->debug_graph, ctx->mp_plan);")
    marker = "    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {\n        const int n_ops = (int) fusion.ops.size();"
    src[TABLE] = replace_once(
        src[TABLE], marker, INDEX + "        const int n_ops = (int) fusion.ops.size();"
    )
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    if mode not in MODES:
        raise ValueError(mode)
    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
