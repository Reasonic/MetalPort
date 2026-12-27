"""Diagnosis only: the schedule check of build_t_prompt_proof on decode's frozen final builds, extended to single dispatches.

The older check looks at whole operations. INT8 rounding, tiles, routing and block kernels run several dispatches per operation and keep
scratch data behind their output or in buffers of their own, so here every dispatch is recorded with its pipeline, its bindings
(also those left over from an earlier dispatch) and the access the compiled kernel reports for each binding.
  hazard  two dispatches without a barrier in between touch the same bytes, at least one writing
  unset   scratch is read that no earlier dispatch of the encoder wrote
  stale   the last writer of that scratch belongs to something else
  noinfo  a pipeline without reported accesses
  cpu     the CPU touches a Metal buffer while a submitted graph is still running (cycle's queued drafts)
A binding inside a buffer reaches to the next binding of the same operation, or to the end of the allocation.
Buffers that hold no tensor of the graph (stored INT8 copies, shared scratch) are listed as MPPROOF private.
Break modes contain deliberate faults in the new kernels. Lines start with MPPROOF.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_final as final
from . import build_t_prompt_proof as proof
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

DEVICE, CONTEXT, BACKEND = "ggml-metal-device.m", "ggml-metal-context.m", "ggml-metal.cpp"
HASHES = {**final.HASHES, **proof.HASHES}
SOURCES_SHA = "a84e411fa7b6"   # staging names a build after this file only
FAULTS = ("Wait", "Order", "Late", "List", "Round", "Tile", "Expert", "Down", "Delta", "Index", "Head", "Unset", "Queue")
MODES = ("orderExact", "orderTile", "orderHead") + tuple("orderBreak" + f for f in FAULTS)


def digest():
    names = ("build_t_decode_final.py", "build_t_prompt_proof.py", "build_t_cycle_chain.py", "t_cycle_chain.h")
    return hashlib.sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in names)).hexdigest()[:12]


if SOURCES_SHA != digest():
    raise ImportError("A source changed: update SOURCES_SHA to " + digest())

RECORD = r"""
extern "C" int mp_proof_access(ggml_metal_pipeline_t pipeline, int idx);
extern "C" const char * mp_proof_name(ggml_metal_pipeline_t pipeline);
extern "C" size_t mp_proof_length(void * buffer);
struct mp_step { int epoch, call; ggml_metal_pipeline_t pipe; mp_bind binds[31]; };
struct mp_steps_t { ggml_metal_pipeline_t pipe = nullptr; mp_bind table[31] = {}; std::vector<mp_step> done; };
static thread_local mp_steps_t mp_steps;
"""

CHECK = r"""
struct mp_region { void * metal; size_t a, b; const void * owner; bool own, extra, write; int step; int index = -1; };
// Operands of matrix products must be declared without const, so the pipeline reports them as written. Read in the shaders one by one:
// each of these is only the left or right operand of a product.
static bool mp_proof_operand(const char * name, int i) {
    static const struct { const char * name; int a, b; } list[] = {
        {"kernel_mp_int8_matmul", 2, -1}, {"kernel_mp_int8_ready", 1, 2}, {"kernel_mp_window_attention", 1, -1}, {"kernel_mp_slim_tile", 2, 4}, {"kernel_mp_slim_tail", 2, 4},
        {"kernel_get_rows_f", 1, 2},   // both declared "device const void *", which the pipeline reports as writable
        {"kernel_mp_delta_plan", 1, 2}, {"kernel_mp_delta_apply", 1, 2}, {"kernel_mp_index_scores", 1, 2}, {"kernel_mp_eight_down", 1, 2}, {"kernel_mp_eight_tail", 1, 2}, {"kernel_mp_eight_gate8", 1, 2}};
    for (const auto & x : list) if (std::strncmp(name, x.name, std::strlen(x.name)) == 0 && (i == x.a || i == x.b)) return true;
    return false;
}
static void mp_steps_check(ggml_metal_op_t ctx, const mp_proof_t & proof, std::vector<mp_step> & steps) {
    size_t split = 0, hazard = 0, unset = 0, stale = 0, noinfo = 0, unknown = 0, pairs = 0, scratch = 0;
    int shown = 0;
    std::unordered_map<void *, bool> shared;   // buffers that hold tensors of this graph
    for (int i = 0; i < ctx->n_nodes(); ++i) for (int s = -1; s < GGML_MAX_SRC; ++s)
        if (const auto * x = s < 0 ? ctx->node(i) : ctx->node(i)->src[s]) if (x->data && (x->buffer || (x->view_src && x->view_src->buffer))) shared[ggml_metal_get_buffer_id(x).metal] = true;
    const auto extent = [](const ggml_tensor * t) { return t->view_src || !t->buffer ? ggml_nbytes(t) : std::max(ggml_nbytes(t), ggml_backend_buft_get_alloc_size(t->buffer->buft, t)); };
    std::unordered_map<const ggml_tensor *, int> place;
    for (int i = 0; i < ctx->n_nodes(); ++i) place[ctx->node(i)] = i;
    std::vector<std::vector<int>> of(proof.done.size());
    for (int j = 0; j < int(steps.size()); ++j) if (steps[j].call < int(of.size())) of[steps[j].call].push_back(j);
    std::unordered_map<std::string, int> seen;
    std::vector<mp_region> before;   // writes so far
    std::vector<mp_region> open;     // everything since the last barrier
    int epoch = -1;
    const auto access = [](ggml_metal_pipeline_t p, int i) { const int how = mp_proof_access(p, i); return how > 1 && mp_proof_operand(mp_proof_name(p), i) ? 1 : how; };
    const auto title = [&](int j) { const auto & k = proof.done[steps[j].call]; return std::string(mp_proof_name(steps[j].pipe)) + "(" + (k.nodes.empty() ? "-" : k.nodes.back()->name) + ")"; };
    for (int k = 0; k < int(of.size()); ++k) {
        const auto & nodes = proof.done[k].nodes;
        for (int j : of[k]) {
            auto & step = steps[j];
            if (step.epoch != epoch) { open.clear(); epoch = step.epoch; }
            std::vector<mp_region> now;
            bool info = false;
            for (int i = 0; i < 31; ++i) {
                const int how = access(step.pipe, i);
                if (how < 0) continue;
                info = true;
                const auto bind = step.binds[i];
                if (how == 0 || !bind.metal) continue;
                const auto next = [&](size_t end) {   // the next place this operation binds in the same buffer, for a write the next one it writes
                    for (int q : of[k]) for (int m = 0; m < 31; ++m) if (access(steps[q].pipe, m) > (how > 1) && steps[q].binds[m].metal == bind.metal && steps[q].binds[m].offs > bind.offs) end = std::min(end, steps[q].binds[m].offs);
                    return end;
                };
                mp_region r = {bind.metal, bind.offs, 0, nullptr, false, false, false, j};
                r.index = i;
                bool outside = false, whole = false;
                int last = -1;
                // Fused binary operations bind the whole second buffer and pass the offsets of the operands as numbers.
                if (i == 2 && bind.offs == 0 && std::strncmp(mp_proof_name(step.pipe), "kernel_bin", 10) == 0) for (const auto * t : nodes) for (int s = 0; s < 2; ++s) if (const auto * x = t->src[s]) if (x->data && std::find(nodes.begin(), nodes.end(), x) == nodes.end()) {
                    const auto id = ggml_metal_get_buffer_id(x);
                    if (id.metal != bind.metal) continue;
                    now.push_back({bind.metal, id.offs, id.offs + ggml_nbytes(x), mp_proof_root(x), false, false, false, j, i});
                    whole = true;
                }
                if (whole) continue;
                const auto own = [&](const ggml_tensor * x) { return std::find(nodes.begin(), nodes.end(), x) != nodes.end(); };
                for (const auto * t : nodes) for (int s = -1; s < GGML_MAX_SRC; ++s) if (const auto * x = s < 0 ? t : t->src[s]) if (x->data) {
                    const auto id = ggml_metal_get_buffer_id(x);
                    if (id.metal != bind.metal || id.offs != bind.offs) continue;
                    outside |= !own(x);
                    // Results that a joined kernel skips may share the address. It writes the last one of the graph, and reads any.
                    const int rank = how > 1 && own(x) ? place[x] : -1;
                    if (rank > last || (rank == last && id.offs + ggml_nbytes(x) >= r.b)) { r.b = id.offs + ggml_nbytes(x); r.owner = mp_proof_root(x); last = rank; }
                }
                r.own = r.owner && !outside;
                if (!r.owner) for (const auto * t : nodes) for (int s = -1; s < GGML_MAX_SRC && !r.owner; ++s) if (const auto * x = s < 0 ? t : t->src[s]) if (x->data) {
                    const auto id = ggml_metal_get_buffer_id(x);
                    if (id.metal != bind.metal || bind.offs <= id.offs || bind.offs >= id.offs + extent(x)) continue;
                    r.owner = mp_proof_root(x);
                    r.own = own(x);
                    r.extra = bind.offs >= id.offs + ggml_nbytes(x);
                    r.b = next(id.offs + (r.extra ? extent(x) : ggml_nbytes(x)));
                }
                if (r.owner && !r.b) continue;
                if (!r.owner && !shared.count(bind.metal)) {
                    r.owner = bind.metal; r.extra = true; r.b = next(mp_proof_length(bind.metal));
                    ++seen[std::string(mp_proof_name(step.pipe)) + " " + std::to_string(i) + (how == 1 ? " read" : " write")];
                }
                if (!r.owner) { ++unknown; if (shown++ < 8) std::fprintf(stderr, "MPPROOF BAD place %s binding %d\n", title(j).c_str(), i); continue; }
                r.write = how > 1;
                now.push_back(r);
                if (how == 3) scratch += r.extra;
            }
            if (!info && step.pipe) { ++noinfo; if (shown++ < 8) std::fprintf(stderr, "MPPROOF BAD noinfo %s\n", title(j).c_str()); }
            for (const auto & r : now) for (const auto & o : open) {
                if (o.metal != r.metal || !(o.write || r.write) || o.a >= r.b || r.a >= o.b) continue;
                if (steps[o.step].call == k && o.write && r.write && o.index == r.index && o.owner == r.owner && (o.a != r.a || std::strstr(mp_proof_name(step.pipe), "_tail"))) {
                    ++split; ++seen[std::string(mp_proof_name(steps[o.step].pipe)) + " and " + mp_proof_name(step.pipe) + " share one output"]; continue;   // another part of the same output
                }
                // The first writes only rows whose expert id is -1, the second only rows on the tile list, which holds no such id.
                if (steps[o.step].call == k && !std::strcmp(mp_proof_name(steps[o.step].pipe), "kernel_mul_mm_id_zero") && !std::strcmp(mp_proof_name(step.pipe), "kernel_mp_compact_down") && r.index == 5) {
                    ++split; ++seen["kernel_mul_mm_id_zero and kernel_mp_compact_down share one output"]; continue;
                }
                ++pairs;
                static std::unordered_map<std::string, int> known_pairs;
                const bool fresh = known_pairs[std::string(mp_proof_name(steps[o.step].pipe)) + mp_proof_name(step.pipe)]++ < 2;
                ++seen[std::string("BAD ") + mp_proof_name(steps[o.step].pipe) + (o.write ? " writes" : " reads") + " beside " + mp_proof_name(step.pipe) + (r.write ? " writes" : " reads")];
                if (++hazard; fresh) { std::fprintf(stderr, "MPPROOF BAD hazard %s %s %d at %zx | %s %s %d at %zx | overlap %zu of %zu and %zu bytes\n", title(o.step).c_str(), o.write ? "writes" : "reads", o.index, o.a, title(j).c_str(), r.write ? "writes" : "reads", r.index, r.a, std::min(o.b, r.b) - std::max(o.a, r.a), o.b - o.a, r.b - r.a);
                    for (int q : {o.step, j}) for (const auto * t : proof.done[steps[q].call].nodes) std::fprintf(stderr, "MPPROOF ... %s %s [%d %d %d] flags %d data %p | %s [%d %d %d] %p\n", ggml_op_desc(t), t->name, int(t->ne[0]), int(t->ne[1]), int(t->ne[2]), int(t->flags), t->data, t->src[0] ? t->src[0]->name : "-", t->src[0] ? int(t->src[0]->ne[0]) : 0, t->src[0] ? int(t->src[0]->ne[1]) : 0, t->src[0] ? int(t->src[0]->ne[2]) : 0, t->src[0] ? t->src[0]->data : nullptr); }
            }
            for (const auto & r : now) if (!r.write && (r.own || r.extra)) {
                const bool alone = !shared.count(r.metal);
                const mp_region * from = nullptr;
                for (size_t q = before.size(); q-- > 0 && !from;) if (before[q].metal == r.metal && before[q].a < r.b && r.a < before[q].b) from = &before[q];
                ++scratch;
                if (!from) {
                    if (alone) { ++seen[std::string(mp_proof_name(step.pipe)) + " reads a buffer nobody writes here"]; continue; }   // stored weights
                    if (!unset++ || shown < 8) { ++shown; std::fprintf(stderr, "MPPROOF BAD unset %s\n", title(j).c_str()); }
                } else if (alone ? steps[from->step].call != k : from->owner != r.owner) {
                    if (!stale++ || shown < 8) { ++shown; std::fprintf(stderr, "MPPROOF BAD stale %s last written by %s\n", title(j).c_str(), title(from->step).c_str()); }
                }
            }
            for (const auto & r : now) { open.push_back(r); if (r.write) before.push_back(r); }
        }
    }
    std::fprintf(stderr, "MPPROOF steps dispatches %zu split %zu scratch %zu hazard %zu unset %zu stale %zu noinfo %zu place %zu\n", steps.size(), split, scratch, hazard, unset, stale, noinfo, unknown);
    for (const auto & [name, n] : seen) std::fprintf(stderr, "MPPROOF %s %s %d\n", name.rfind("BAD ", 0) == 0 ? "pair" : "private", name.c_str(), name.rfind("BAD ", 0) == 0 ? n : 0);
    std::unordered_map<std::string, int> kinds;
    for (const auto & s : steps) if (s.pipe && std::strstr(mp_proof_name(s.pipe), "kernel_mp_")) ++kinds[mp_proof_name(s.pipe)];
    std::string all;
    for (const auto & [name, n] : kinds) all += " " + name + "=" + std::to_string(n);
    std::fprintf(stderr, "MPPROOF used%s\n", all.c_str());
}
"""

CPU = r"""
extern "C" const char * mp_proof_busy(const void * a, size_t size, bool write);
static void mp_proof_cpu(const char * what, const ggml_tensor * t, size_t offset, size_t size, bool write) {
    static size_t bad = 0, all = 0, beside = 0;
    ++all;
    const char * by = mp_proof_busy((const char *) t->data + offset, size, write);
    if (by && by[0] == ' ') ++beside;   // a graph runs, but it does not touch these bytes in a conflicting way
    else if (by) { ++bad; if (bad <= 20) std::fprintf(stderr, "MPPROOF BAD cpu %s %s while %s runs\n", what, t->name, by); }
    if (all % 200 == 1 || beside % 20 == 1) std::fprintf(stderr, "MPPROOF cpu calls so far %zu beside a running graph %zu bad %zu\n", all, beside, bad);
}
"""

BUSY = r"""
// Command buffers of the last graphs, with the bytes that their nodes and the queued input copies read and write.
struct mp_proof_range { size_t a, b; bool write; char name[40]; };
static struct mp_proof_sent { id<MTLCommandBuffer> cb; struct mp_proof_range * r; int n; } mp_proof_ring[64];
static int mp_proof_at;
static size_t mp_proof_queued;
static void mp_proof_submit(id<MTLCommandBuffer> cb, const struct ggml_cgraph * gf, int i0, int i1) {
    struct mp_proof_sent * last = &mp_proof_ring[(mp_proof_at + 63) % 64], * s = &mp_proof_ring[mp_proof_at];
    if (last->cb && last->cb.status < MTLCommandBufferStatusCompleted && ++mp_proof_queued % 500 == 1) fprintf(stderr, "MPPROOF queued behind a running graph %zu\n", mp_proof_queued);
    if (s->cb) { if (s->cb.status < MTLCommandBufferStatusCompleted) fprintf(stderr, "MPPROOF BAD ring too small\n"); [s->cb release]; free(s->r); }
    s->cb = [cb retain]; s->n = 0;
    s->r = malloc(sizeof(*s->r)*(size_t)(i1 - i0)*(GGML_MAX_SRC + 1));
    for (int i = i0; i < i1; ++i) for (int k = -1; k < GGML_MAX_SRC; ++k) {
        const struct ggml_tensor * n = gf->nodes[i], * t = k < 0 ? n : n->src[k];
        if (!t || !t->data || (k < 0 && (n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE))) continue;
        struct mp_proof_range * r = &s->r[s->n++];
        r->a = (size_t) t->data; r->b = r->a + ggml_nbytes(t); r->write = k < 0;
        snprintf(r->name, sizeof(r->name), "%s", n->name);
    }
    mp_proof_at = (mp_proof_at + 1) % 64;
}
const char * mp_proof_busy(const void * data, size_t size, bool write) {
    const size_t a = (size_t) data, b = a + size;
    const char * found = NULL;
    for (int i = 0; i < 64; ++i) {
        struct mp_proof_sent * s = &mp_proof_ring[i];
        if (!s->cb || s->cb.status >= MTLCommandBufferStatusCompleted) continue;
        if (!found) found = " ";
        for (int k = 0; k < s->n; ++k) if ((write || s->r[k].write) && s->r[k].a < b && a < s->r[k].b) return s->r[k].name;
    }
    return found;
}
"""


def cut(text, start, old, new=""):
    """Replace the first `old` after `start`."""
    if text.count(start) != 1:
        raise ValueError("Unexpected source: " + start[:80])
    at = text.index(old, text.index(start))
    return text[:at] + new + text[at + len(old):]


def apply(src, fault=""):
    reset = "    ggml_metal_op_concurrency_reset(ctx);\n"
    host = src[HOST]
    if fault == "Round":    # INT8 product beside the rounding of its inputs
        host = cut(host, "    mp_int8_round(ctx, \"kernel_mp_int8_inputs\"", reset)
    if fault == "Unset":    # INT8 product whose inputs were never rounded
        at = host.index("    mp_int8_round(ctx, \"kernel_mp_int8_inputs\"")
        host = host[:at] + host[host.index(";\n", at) + 2:]
    # Without these waits a kernel could run on an unfinished tile list and hang the GPU (run 131609). So the wait stays on the GPU
    # and is only hidden from the check, which must then report what the wait protects.
    hide = lambda wait: (wait, wait.replace(";\n", "; --mp_proof.epoch;\n"))
    if fault == "Expert":   # INT8 experts beside the rounding of their inputs and the tile list
        host = cut(host, "        // this barrier is always needed because the next kernel has to wait for the id maps to be computed\n", *hide("        ggml_metal_op_concurrency_reset(ctx);\n"))
    if fault == "Down":
        host = cut(host, "                    if (x8.on) ggml_metal_op_concurrency_reset(ctx);\n", "                    if (x8.on) ggml_metal_op_concurrency_reset(ctx);\n", "                    if (x8.on) { ggml_metal_op_concurrency_reset(ctx); --mp_proof.epoch; }\n")
    if fault == "Delta":
        host = cut(host, "            ggml_metal_encoder_set_pipeline(enc, plan);\n", *hide("            ggml_metal_encoder_memory_barrier(enc);\n"))
    if fault == "Index":
        host = cut(host, "            ggml_metal_encoder_set_pipeline(enc, keys);\n", *hide("            ggml_metal_encoder_memory_barrier(enc);\n"))
    if fault == "Head":
        host = cut(host, "    ggml_metal_encoder_dispatch_threadgroups(enc, draft ? (rows + 63)/64 : rows/32, 1, 1, threads, 1, 1);\n", *hide(reset))
    if fault == "Tile":     # a check's joint tile kernel beside the product that reads it
        host = cut(host, "                ggml_metal_encoder_dispatch_threadgroups(enc, ne01/4,1,ne20*ne21,32,2,1);\n", "                ggml_metal_op_concurrency_reset(ctx);\n")
    if fault == "Late":     # the late convolution ignores what is written in between
        host = replace_once(host, "for (const auto * t : {input, rows, filter}) if ((t != input || i > c) && !mp_apart(m, t)) return false;", "")
        host = replace_once(host, "    for (int i = from + 1; i < to; ++i) if (!mp_apart(ctx->node(i), t)) return false;\n", "")
    src[HOST] = host
    src = proof.apply(src, fault if fault in ("Wait", "Order", "List") else "")
    host = src[HOST]
    host = replace_once(host, "static thread_local mp_proof_t mp_proof;\n", "static thread_local mp_proof_t mp_proof;\n" + RECORD)
    host = replace_once(host, "    mp_proof.now.last = mp_proof.epoch;\n", """    mp_proof.now.last = mp_proof.epoch;
    if (a > 0 && b > 0 && c > 0) {
        mp_step s = {mp_proof.epoch, int(mp_proof.done.size()), mp_steps.pipe, {}};
        std::copy(std::begin(mp_steps.table), std::end(mp_steps.table), s.binds);
        mp_steps.done.push_back(s);
    }
""")
    host = replace_once(host, "    ggml_metal_encoder_set_buffer(enc, id, idx);\n}\nstatic void mp_proof_barrier", """    GGML_ASSERT(idx >= 0 && idx < 31);
    mp_steps.table[idx] = {id.metal, id.offs};
    ggml_metal_encoder_set_buffer(enc, id, idx);
}
static void mp_proof_bytes(ggml_metal_encoder_t enc, void * data, size_t size, int idx) {
    mp_steps.table[idx] = {nullptr, 0};
    ggml_metal_encoder_set_bytes(enc, data, size, idx);
}
static void mp_proof_pipeline(ggml_metal_encoder_t enc, ggml_metal_pipeline_with_params p) {
    mp_steps.pipe = p.pipeline;
    ggml_metal_encoder_set_pipeline(enc, p);
}
static void mp_proof_barrier""")
    host = replace_once(host, "#define ggml_metal_encoder_memory_barrier mp_proof_barrier\n", "#define ggml_metal_encoder_memory_barrier mp_proof_barrier\n#define ggml_metal_encoder_set_bytes mp_proof_bytes\n#define ggml_metal_encoder_set_pipeline mp_proof_pipeline\n")
    host = replace_once(host, "    if (idx == 0) mp_proof = {};\n", "    if (idx == 0) { mp_proof = {}; mp_steps = {}; }\n")
    host = replace_once(host, "static void mp_proof_check(ggml_metal_op_t ctx) {\n", CHECK + "static void mp_proof_check(ggml_metal_op_t ctx) {\n")
    host = replace_once(host, "    mp_proof = {};\n    if (!ctx->mem_ranges) return;\n", "    mp_proof = {};\n    auto steps = std::move(mp_steps);\n    mp_steps = {};\n    if (!ctx->mem_ranges) { std::fprintf(stderr, \"MPPROOF serial encoder\\n\"); return; }\n    mp_steps_check(ctx, proof, steps.done);\n")
    # Buffers without any tensor of this graph are judged per dispatch above.
    host = replace_once(host, "            if (!known) say(4,", "            if (!known) {\n                known = true;\n                for (int i = 0; i < n && known; ++i) for (int s = -1; s < GGML_MAX_SRC && known; ++s) if (const auto * x = s < 0 ? ctx->node(i) : ctx->node(i)->src[s]) if (x->data) known = ggml_metal_get_buffer_id(x).metal != bind.metal;\n            }\n            if (!known) say(4,")
    src[HOST] = host

    text = src[DEVICE]
    mark = "struct ggml_metal_pipeline {\n    id<MTLComputePipelineState> obj;\n"
    text = replace_once(text, mark, mark + "    char mp_name[96];\n    signed char mp_access[31];\n    bool mp_info;\n")
    text = replace_once(text, "[device newComputePipelineStateWithFunction:mtl_function error:&error];", "nil;\n        MTLComputePipelineReflection * mp_seen = nil;\n        obj = [device newComputePipelineStateWithFunction:mtl_function options:MTLPipelineOptionBindingInfo reflection:&mp_seen error:&error];")
    text = replace_once(text, "        res.pipeline->obj = obj;\n", """        res.pipeline->obj = obj;
        snprintf(res.pipeline->mp_name, sizeof(res.pipeline->mp_name), "%s", base);
        res.pipeline->mp_info = mp_seen != nil;
        for (id<MTLBinding> b in mp_seen.bindings) if (b.type == MTLBindingTypeBuffer && b.index < 31 && b.used)
            res.pipeline->mp_access[b.index] = b.access == MTLBindingAccessReadOnly ? 1 : b.access == MTLBindingAccessWriteOnly ? 2 : 3;
""")
    mark = "void ggml_metal_encoder_free(ggml_metal_encoder_t encoder) {\n"
    text = replace_once(text, mark, """int mp_proof_access(ggml_metal_pipeline_t p, int idx) { return p && p->mp_info ? p->mp_access[idx] : -1; }
const char * mp_proof_name(ggml_metal_pipeline_t p) { return p ? p->mp_name : "-"; }
size_t mp_proof_length(void * buffer) { return [(id<MTLBuffer>) buffer length]; }
""" + mark)
    src[DEVICE] = text

    text = src[CONTEXT]
    mark = "#include <time.h>\nstatic bool mp_chain_waits(void);\n"
    text = replace_once(text, mark, mark + BUSY)
    text = replace_once(text, "                mp_chain_note(cmd_buf, gf->n_nodes, i0);\n                [cmd_buf commit];\n", "                mp_chain_note(cmd_buf, gf->n_nodes, i0);\n                [cmd_buf commit];\n                mp_proof_submit(cmd_buf, gf, i0, i1);\n")
    src[CONTEXT] = text

    text = src[BACKEND]
    mark = 'const void * mp_chain_api(void);\n}\n'
    text = replace_once(text, mark, mark + "#include <cstdio>\n" + CPU)
    many = "    for (size_t i = 0; i < n_tensors; ++i) mp_proof_cpu(%s);\n"
    calls = {"memset_tensor": '    mp_proof_cpu("memset", tensor, offset, size, true);\n', "get_tensor": '    mp_proof_cpu("read", tensor, offset, size, false);\n',
             "clear": "    { ggml_tensor all = {}; all.data = ggml_backend_buffer_get_base(buffer); mp_proof_cpu(\"clear\", &all, 0, ggml_backend_buffer_get_size(buffer), true); }\n",
             "cpy_tensor": '    mp_proof_cpu("copy to", dst, 0, ggml_nbytes(dst), true);\n    mp_proof_cpu("copy from", src, 0, ggml_nbytes(src), false);\n',
             "set_tensor_n": many % '"write", tensors[i], offsets[i], sizes[i], true', "get_tensor_n": many % '"read", tensors[i], offsets[i], sizes[i], false'}
    for kind in ("shared", "private"):
        for name, call in calls.items():
            at = text.index("{\n", text.index(f" ggml_backend_metal_buffer_{kind}_{name}(ggml_backend_buffer_t buffer")) + 2
            text = text[:at] + call + text[at:]
    if text.count("    ggml_metal_buffer_set_tensor(ctx, tensor, data, offset, size);\n") != 2:
        raise ValueError("Unexpected tensor writes")
    text = text.replace("    ggml_metal_buffer_set_tensor(ctx, tensor, data, offset, size);\n", '    mp_proof_cpu("write", tensor, offset, size, true);\n    ggml_metal_buffer_set_tensor(ctx, tensor, data, offset, size);\n')
    if fault == "Queue":    # every 50th input of a queued graph is written at once
        text = replace_once(text, "    if (mp_chain_write(tensor, data, offset, size)) return;\n", "    static int calls = 0;\n    if (++calls % 50 && mp_chain_write(tensor, data, offset, size)) return;\n")
    src[BACKEND] = text
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    fault = mode.removeprefix("orderBreak") if "Break" in mode else ""
    base = {"orderExact": "finalExactChain", "orderTile": "finalTileChain"}.get(mode, "finalHeadChain")
    return apply(final.patch_sources(raw, base), fault)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
