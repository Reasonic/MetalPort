"""Diagnosis only: compare every encoded schedule with the true dependencies of its graph, node by node.

Matching hashes can hide a race, so this checks the order itself, independently of the encoder's own range lists.
When the graph optimizer returns: every pair of nodes that touch the same tensor, at least one writing, keeps its original order.
When an encoder ends, from recorded dispatches, barriers and buffer bindings:
  order     nodes with overlapping memory, at least one writing, run in graph order with a barrier in between, or in one kernel
  value     the last writer of every byte range that is read is the tensor the graph names
  unwritten no kernel reads a result that an earlier kernel skipped
  missing   every node was carried out by some kernel
  unknown   every bound buffer belongs to a tensor that the kernel declared to the barrier logic
Ranges are exact: byte size of views, allocated size of results. Results without a binding count as not written.
Lines start with MPPROOF. The Break modes contain deliberate faults, to show that the check finds them.
"""
from . import build_t_prompt_chain as chain
from . import build_t_prompt_few as few
from . import build_t_prompt_more as more
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

HASHES, COMMON = more.HASHES, more.COMMON
ARMS = {"proofBase": "moreBase", "proofAll": "moreAll", "proofChain": "chain512", "proofFew": "fewQuick", "proofFewList": "fewQuick", "proofBreakOrder": "moreAll", "proofBreakWait": "moreAll", "proofBreakLate": "moreAll", "proofBreakList": "moreAll"}
MODES = tuple(ARMS)

RECORD = r"""
struct mp_bind { void * metal; size_t offs; };
struct mp_kernel { int first = -1, last = -1; std::vector<mp_bind> binds; std::vector<const ggml_tensor *> nodes; };
struct mp_proof_t { int epoch = 0; bool open = false; mp_kernel now; std::vector<mp_kernel> done; int failed = 0; };
static thread_local mp_proof_t mp_proof;
static void mp_proof_dispatch(ggml_metal_encoder_t enc, int a, int b, int c, int d, int e, int f) {
    if (mp_proof.now.first < 0) mp_proof.now.first = mp_proof.epoch;
    mp_proof.now.last = mp_proof.epoch;
    ggml_metal_encoder_dispatch_threadgroups(enc, a, b, c, d, e, f);
}
static void mp_proof_bind(ggml_metal_encoder_t enc, ggml_metal_buffer_id id, int idx) {
    if (id.metal) mp_proof.now.binds.push_back({id.metal, id.offs});
    ggml_metal_encoder_set_buffer(enc, id, idx);
}
static void mp_proof_barrier(ggml_metal_encoder_t enc) { ++mp_proof.epoch; ggml_metal_encoder_memory_barrier(enc); }
#define MP_NOTE(t) mp_proof.now.nodes.push_back(t)
#define ggml_metal_encoder_dispatch_threadgroups mp_proof_dispatch
#define ggml_metal_encoder_set_buffer mp_proof_bind
#define ggml_metal_encoder_memory_barrier mp_proof_barrier

"""

CHECK = r"""
static const ggml_tensor * mp_proof_root(const ggml_tensor * t) { while (t->view_src) t = t->view_src; return t; }
struct mp_access { const ggml_tensor * root; const ggml_tensor * node; size_t a, b; int kernel; int at; bool write; };
static void mp_proof_check(ggml_metal_op_t ctx) {
    auto proof = std::move(mp_proof);
    mp_proof = {};
    if (!ctx->mem_ranges) return;
    const int n = ctx->n_nodes();
    std::unordered_map<const ggml_tensor *, int> place, owner;
    for (int i = 0; i < n; ++i) place[ctx->node(i)] = i;
    size_t bad[5] = {}, pairs = 0, shared = 0, quiet = 0;
    std::vector<const ggml_tensor *> idle;   // encoded without a dispatch
    int shown = 0;
    const auto say = [&](int kind, const ggml_tensor * a, const ggml_tensor * b) {
        static const char * names[] = {"order", "value", "unwritten", "missing", "unknown"};
        if (!bad[kind]++ || shown < 6) { ++shown; std::fprintf(stderr, "MPPROOF BAD %s %s %s | %s %s\n", names[kind], a ? ggml_op_desc(a) : "-", a ? a->name : "-", b ? ggml_op_desc(b) : "-", b ? b->name : "-"); }
    };
    const auto extent = [](const ggml_tensor * t) { return t->view_src || !t->buffer ? ggml_nbytes(t) : std::max(ggml_nbytes(t), ggml_backend_buft_get_alloc_size(t->buffer->buft, t)); };
    std::vector<mp_access> list;
    std::vector<std::pair<const ggml_tensor *, int>> again;
    std::unordered_map<const ggml_tensor *, bool> written;
    for (int k = 0; k < int(proof.done.size()); ++k) for (const auto * t : proof.done[k].nodes) {
        if (!place.count(t)) continue;
        const auto it = owner.find(t);
        if (it == owner.end()) owner[t] = k;
        else if (it->second != k) again.push_back({t, k});   // a later kernel reads some inputs of this node itself
    }
    for (int k = 0; k < int(proof.done.size()); ++k) {
        const auto & kernel = proof.done[k];
        for (const auto & bind : kernel.binds) {
            bool known = false;
            for (const auto * t : kernel.nodes) {
                for (int s = -1; s < GGML_MAX_SRC && !known; ++s) if (const auto * x = s < 0 ? t : t->src[s]) {
                    const auto id = ggml_metal_get_buffer_id(x);
                    known = id.metal == bind.metal && bind.offs >= id.offs && bind.offs <= id.offs + extent(x);
                }
                if (known) break;
            }
            // Binary operations bind the whole buffer and pass the offset of the second input as a number.
            for (const auto * t : kernel.nodes) if (bind.offs == 0 && (t->op == GGML_OP_ADD || t->op == GGML_OP_MUL || t->op == GGML_OP_SUB || t->op == GGML_OP_DIV))
                for (const auto * x : t->src) known |= x && ggml_metal_get_buffer_id(x).metal == bind.metal;
            if (!known) say(4, kernel.nodes.empty() ? nullptr : kernel.nodes[0], nullptr);
        }
    }
    for (int i = 0; i < n; ++i) {
        const auto * t = ctx->node(i);
        const auto it = owner.find(t);
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;   // the model asks for no result here, a reader would show up as unwritten
        if (it == owner.end() || proof.done[it->second].first < 0) { if (it == owner.end()) say(3, t, nullptr); else if (idle.size() < 4) idle.push_back(t); quiet += it != owner.end(); continue; }
        const auto & kernel = proof.done[it->second];
        for (int s = 0; s < GGML_MAX_SRC; ++s) if (const auto * x = t->src[s]) if (x->data) {
            const auto * r = mp_proof_root(x);
            const auto made = owner.find(r);
            const bool inside = made != owner.end() && made->second == it->second;
            if (!inside) list.push_back({r, t, size_t(x->data), size_t(x->data) + ggml_nbytes(x), it->second, i, false});
        }
        // Joined copies are written once. A later kernel that names the node again reads its inputs, where it binds them.
        for (const auto & [u, k] : again) if (u == t) for (const auto * x : t->src) if (x && x->data) {
            const auto id = ggml_metal_get_buffer_id(x);
            bool bound = false;
            for (const auto & bind : proof.done[k].binds) bound |= bind.metal == id.metal && bind.offs == id.offs;
            const auto made = owner.find(mp_proof_root(x));
            if (bound && !(made != owner.end() && made->second == k)) list.push_back({mp_proof_root(x), t, size_t(x->data), size_t(x->data) + ggml_nbytes(x), k, i, false});
        }
        const auto id = ggml_metal_get_buffer_id(t);
        bool real = false;
        for (const auto & bind : kernel.binds) real |= bind.metal == id.metal && bind.offs == id.offs;
        // One address holds one result per kernel. If a later result of the same kernel starts there, this one was only passed through.
        if (real) for (const auto * u : kernel.nodes) if (place.count(u) && place[u] > i && owner[u] == it->second && u->data == t->data && mp_proof_root(u) != mp_proof_root(t)) real = false;
        written[t] = real;
        if (real) list.push_back({mp_proof_root(t), t, size_t(t->data), size_t(t->data) + extent(t), it->second, i, true});
    }
    for (size_t j = 0; j < list.size(); ++j) {
        const auto & b = list[j];
        const mp_access * source = nullptr;
        if (!b.write) {
            const auto made = written.find(b.root);
            if (made != written.end() && !made->second && !b.root->view_src) say(2, b.root, b.node);
        }
        for (size_t i = j; i-- > 0;) {
            const auto & a = list[i];
            if (!(a.write || b.write) || a.a >= b.b || b.a >= a.b || a.at == b.at) continue;
            ++pairs;
            if (a.write && !b.write && !source) source = &a;
            if (a.kernel == b.kernel) { shared += a.root != b.root; continue; }
            const auto & x = proof.done[a.kernel], & y = proof.done[b.kernel];
            if (a.kernel > b.kernel || x.last >= y.first) {
                say(0, a.node, b.node);
                if (bad[0] <= 3) std::fprintf(stderr, "MPPROOF ... %s [%zx %zx) kernel %d barriers %d-%d | %s [%zx %zx) kernel %d barriers %d-%d | first names %s, second %s\n", a.write ? "write" : "read", a.a, a.b, a.kernel, x.first, x.last,
                    b.write ? "write" : "read", b.a, b.b, b.kernel, y.first, y.last, a.root->name, b.root->name);
            }
        }
        if (source && source->root != b.root) say(1, source->node, b.node);
    }
    std::fprintf(stderr, "MPPROOF encoder nodes %d kernels %zu waits %d pairs %zu shared %zu order %zu value %zu unwritten %zu missing %zu unknown %zu idle %zu\n",
                 n, proof.done.size(), proof.epoch, pairs, shared, bad[0], bad[1], bad[2], bad[3], bad[4], quiet);
    for (const auto * t : idle) std::fprintf(stderr, "MPPROOF IDLE %s %s [%d %d %d] same place %d\n", ggml_op_desc(t), t->name, int(t->ne[0]), int(t->ne[1]), int(t->ne[2]), int(t->src[0] && t->src[0]->data == t->data));
}
static void mp_proof_close() {
    if (mp_proof.now.first >= 0 || !mp_proof.now.nodes.empty()) mp_proof.done.push_back(std::move(mp_proof.now));
    mp_proof.now = {};
}
"""

ORDER = r"""
// Every pair of nodes that touch one tensor, at least one writing, must keep the order the model gave.
static void mp_proof_order(const std::vector<ggml_tensor *> & before, const ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, int> now;
    for (int i = 0; i < gf->n_nodes; ++i) now[gf->nodes[i]] = i;
    const auto root = [](const ggml_tensor * t) { while (t->view_src) t = t->view_src; return t; };
    struct use { int was, is; bool write; };
    std::unordered_map<const ggml_tensor *, std::vector<use>> uses;
    size_t bad = now.size() != before.size(), moved = 0, pairs = 0;
    for (int i = 0; i < int(before.size()); ++i) {
        const auto * t = before[i];
        if (!now.count(t)) { ++bad; continue; }
        moved += now[t] != i;
        for (const auto * s : t->src) if (s) uses[root(s)].push_back({i, now[t], false});
        for (const auto * s : t->src) if (s && now.count(s) && now[s] >= now[t] && ++bad <= 6) std::fprintf(stderr, "MPPROOF BAD moved source %s | %s\n", s->name, t->name);
        // An empty node only names memory, but it must still follow the result it names.
        uses[root(t)].push_back({i, now[t], !ggml_op_is_empty(t->op) && !ggml_is_empty(t)});
    }
    for (const auto & [t, list] : uses) for (size_t j = 0; j < list.size(); ++j) for (size_t i = 0; i < j; ++i) {
        if (!(list[i].write || list[j].write) || list[i].was == list[j].was) continue;
        ++pairs;
        if (list[i].is >= list[j].is && ++bad <= 6) std::fprintf(stderr, "MPPROOF BAD moved %s | %s\n", before[list[i].was]->name, before[list[j].was]->name);
    }
    std::fprintf(stderr, "MPPROOF graph nodes %zu moved %zu pairs %zu bad %zu\n", before.size(), moved, pairs, bad);
}
"""


LIST = r"""
    // Every kernel with its wait, and what the wait was for. S: reads a result, M: only the memory is used again.
    for (int k = 0; k < int(proof.done.size()); ++k) {
        const auto & kernel = proof.done[k];
        if (kernel.first < 0) continue;
        std::string text, why;
        for (const auto * t : kernel.nodes) { text += std::string(" ") + ggml_op_desc(t) + ":" + (t->name[0] ? t->name : "-"); }
        for (const auto & b : list) if (b.kernel == k) for (const auto & a : list) {
            if (a.kernel >= k || !(a.write || b.write) || a.a >= b.b || b.a >= a.b || proof.done[a.kernel].last != kernel.first - 1) continue;
            why += std::string(a.write && !b.write && a.root == b.root ? " S:" : " M:") + a.node->name + ">" + b.node->name;
        }
        const auto * t = kernel.nodes.empty() ? nullptr : kernel.nodes.back();
        std::fprintf(stderr, "MPPROOF LIST %d %d-%d [%d %d %d]%s | %s\n", k, kernel.first, kernel.last, t ? int(t->ne[0]) : 0, t ? int(t->ne[1]) : 0, t ? int(t->ne[2]) : 0, text.substr(0, 400).c_str(), why.substr(0, 400).c_str());
    }
"""


def apply(src, fault="", listing=False):
    host = src[HOST]
    host = replace_once(host, "#include <limits>\n", "#include <limits>\n#include <unordered_map>\n#include <vector>\n#include <cstdio>\n#include <string>\n")
    host = replace_once(host, "// threadgroups needed to fill the GPU\n", RECORD + "// threadgroups needed to fill the GPU\n")
    check = replace_once(CHECK, '    std::fprintf(stderr, "MPPROOF encoder nodes', LIST + '    std::fprintf(stderr, "MPPROOF encoder nodes') if listing else CHECK
    host = replace_once(host, "void ggml_metal_op_free(ggml_metal_op_t ctx) {\n", check + "void ggml_metal_op_free(ggml_metal_op_t ctx) {\n    mp_proof_check(ctx);\n")
    mark = "static bool ggml_metal_op_concurrency_add(ggml_metal_op_t ctx, const ggml_tensor * node) {\n"
    host = replace_once(host, mark, mark + "    mp_proof.now.nodes.push_back(node);\n")
    mark = "    int res = ggml_metal_op_encode_impl(ctx, idx);\n"
    host = replace_once(host, mark, "    if (idx == 0) mp_proof = {};\n" + mark + "    mp_proof_close();\n")
    # Faults that the check must find.
    if fault == "Wait":
        host = replace_once(host, "    return ggml_mem_ranges_check(ctx->mem_ranges, node);\n", "    static thread_local int calls = 0;\n    const bool ok = ggml_mem_ranges_check(ctx->mem_ranges, node);\n    return ok || ++calls % 200 == 0;\n")
    if fault == "Late":   # the output norm of a few tokens reads a gate that a skipped check would have refused
        host = replace_once(host, "for (const auto * t : {input, rows, filter}) if (!mp_apart(m, t)) return false;", "")
        host = replace_once(host, "    for (int i = from + 1; i < to; ++i) if (!mp_apart(ctx->node(i), t)) return false;\n    return true;", "    return true;")
    if fault == "List":   # a late kernel that forgets to declare one of its nodes
        host = replace_once(host, "    mp_late_done(ctx, {mm, scale, out});", "    mp_late_done(ctx, {scale, out});")
    src[HOST] = host
    text = src[COMMON]
    text = replace_once(text, "#include <vector>\n", "#include <vector>\n#include <cstdio>\n#include <unordered_map>\n")
    mark = "void ggml_graph_optimize(ggml_cgraph * gf) {\n"
    text = replace_once(text, mark, ORDER + mark + "    const std::vector<ggml_tensor *> mp_before(gf->nodes, gf->nodes + gf->n_nodes);\n")
    end = text.rindex("}")
    text = text[:end] + "    mp_proof_order(mp_before, gf);\n" + text[end:]
    if fault == "Order":
        text = replace_once(text, "if ((is_empty || h_check(mrs0, node1)) && h_check(mrs1, node1)) {", "if ((is_empty || h_check(mrs0, node1)) && (i1 % 50 == 0 || h_check(mrs1, node1))) {")
    src[COMMON] = text
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return apply({"proofChain": chain, "proofFew": few, "proofFewList": few}.get(mode, more).patch_sources(raw, ARMS[mode]), mode.removeprefix("proofBreak") if "Break" in mode else "", mode.endswith("FewList"))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
