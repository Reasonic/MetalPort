// Runs the host code of museApartAll and museApartOnce (build_t_muse_apart) on a graph like one layer of Muse, without a GPU.
// Every kernel call is recorded. A piece of memory holds a text that says how it was calculated, so both builds must leave
// the same text in every output. A read of something that is not there, or two calls between two barriers that touch the same
// bytes, of which one writes, is an error. HOST_FILE defines the namespaces every and once. Written by test_t_muse_apart.py.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>
#define GGML_PAD(x, n) (((x) + (n) - 1)/(n)*(n))
struct ggml_tensor { std::string name; long ne[2]; const ggml_tensor * src[2]; char * data; size_t alloc; };
static size_t ggml_nelements(const ggml_tensor * t) { return t->ne[0]*t->ne[1]; }
static size_t ggml_nbytes(const ggml_tensor * t) { return 4*ggml_nelements(t); }
struct ggml_metal_buffer_id { void * metal; size_t offs; };
static ggml_metal_buffer_id ggml_metal_get_buffer_id(const ggml_tensor * t) { return {(void *) 1, size_t(t->data)}; }
static bool mp_apart(const ggml_tensor * a, const ggml_tensor * b) { return a->data + a->alloc <= b->data || b->data + b->alloc <= a->data; }
static bool mp_muse_uniform(const ggml_tensor *) { return true; }
struct props { bool has_tensor = true; size_t max_theadgroup_memory_size = 32768; };
static const props * ggml_metal_device_get_props(int) { static props p; return &p; }
static void * ggml_metal_device_get_obj(int) { return nullptr; }

static bool bad;
static void fail(const std::string & why) { if (!bad) std::puts(why.c_str()); bad = true; }
struct Piece { size_t from, to; std::string text; };
struct Use { void * buffer; size_t from, to; bool write; std::string who; };
struct Gpu {
    std::map<void *, std::vector<Piece>> memory;
    std::vector<Use> uses;      // since the last barrier
    std::map<std::string, int> calls;
    std::string name; int dims[4]; ggml_metal_buffer_id at[9];
    void touch(ggml_metal_buffer_id b, size_t bytes, bool write, const std::string & who) {
        for (const auto & u : uses) if (u.buffer == b.metal && u.from < b.offs + bytes && b.offs < u.to && (write || u.write)) fail(who + " and " + u.who + " touch the same bytes without a barrier");
        uses.push_back({b.metal, b.offs, b.offs + bytes, write, who});
    }
    std::string read(ggml_metal_buffer_id b, size_t bytes, const std::string & who) {
        touch(b, bytes, false, who);
        for (const auto & p : memory[b.metal]) if (p.from == b.offs && p.to >= b.offs + bytes) return p.text;
        fail(who + " reads something that is not there");
        return "?";
    }
    void write(ggml_metal_buffer_id b, size_t bytes, const std::string & text, const std::string & who) {
        touch(b, bytes, true, who);
        auto & m = memory[b.metal];
        m.erase(std::remove_if(m.begin(), m.end(), [&](const Piece & p) { return p.from < b.offs + bytes && b.offs < p.to; }), m.end());
        m.push_back({b.offs, b.offs + bytes, text});
    }
    void run() {
        const size_t K = dims[0], M = dims[1], N = dims[2], C = dims[3], T = (N + 127)/128, w = M*K/256*144;
        const bool all = K <= 8192;
        // For each kernel the bytes of its arguments, below zero for what it writes.
        const long L = all ? 1 : T;
        const std::map<std::string, std::vector<long>> known = {
            {"kernel_mp_flat_rows_1", {long(w), -long(4*M)}}, {"kernel_mp_apart_sizes", {long(4*N*K), -long(4*N)}},
            {"kernel_mp_apart_peaks", {long(4*N*K), long(4*N), -long(2*T*K)}}, {"kernel_mp_apart_pick", {long(2*L*K), -long(L*K/8), -long(4*L*C)}},
            {"kernel_mp_apart_weights", {long(w), long(4*C), long(4*M), -long(M*C)}},
            {"kernel_mp_apart_inputs", {long(4*N*K), long(L*K/8), long(4*L*C), -long(N*K), -long(2*N*C), -long(8*N)}},
            {"kernel_mp_apart_matmul", {long(w), long(N*K), long(2*N*C), long(8*N), all ? long(M*C) : long(4*T*C), long(4*M), -long(4*M*N)}}};
        ++calls[name];
        std::string text = name + "(";
        if (name == "kernel_mp_apart_join") {
            text += read(at[1], 2*T*K, name) + ")";
            uses.pop_back();
            write(at[1], 2*T*K, text, name);
            return;
        }
        auto it = known.find(name.size() > 4 && name.substr(name.size() - 4) == "_all" ? name.substr(0, name.size() - 4) : name);
        if (it == known.end()) { fail("no such kernel: " + name); return; }
        int i = 1;
        for (long bytes : it->second) { if (bytes > 0) text += read(at[i], bytes, name) + ","; ++i; }
        i = 1;
        for (long bytes : it->second) { if (bytes < 0) write(at[i], -bytes, text + ")" + std::to_string(i), name); ++i; }
    }
};
typedef Gpu * ggml_metal_encoder_t;
struct pipe { const char * pipeline; };
static int ggml_metal_pipeline_max_theads_per_threadgroup(pipe) { return 1024; }
static void ggml_metal_encoder_set_pipeline(Gpu * g, pipe p) { g->name = p.pipeline; }
static void ggml_metal_encoder_set_bytes(Gpu * g, const void * p, size_t, int) { std::copy_n((const int *) p, 4, g->dims); }
static void ggml_metal_encoder_set_buffer(Gpu * g, ggml_metal_buffer_id b, int i) { g->at[i] = b; }
static void ggml_metal_encoder_set_threadgroup_memory_size(Gpu *, size_t, int) {}
static void ggml_metal_encoder_dispatch_threadgroups(Gpu * g, int, int, int, int, int, int) { g->run(); }
static size_t scratch_bytes;
extern "C" void * ggml_mp_muse_scratch(void *, size_t bytes) { scratch_bytes = std::max(scratch_bytes, bytes); return (void *) 2; }

#define CONTEXT(...) \
    struct ggml_metal_op { int dev = 0; Gpu * enc; std::vector<const ggml_tensor *> nodes; std::vector<Use> ranges; const ggml_tensor * node(int i) const { return nodes[i]; } __VA_ARGS__ }; \
    typedef ggml_metal_op * ggml_metal_op_t; \
    static void ggml_metal_op_concurrency_reset(ggml_metal_op_t c) { c->enc->uses.clear(); c->ranges.clear(); } \
    static pipe mp_late_pipeline(ggml_metal_op_t, const char * name) { return {name}; }
#include HOST_FILE

// The graph of one layer. to is the tensor that a node writes to when that is not its own memory.
struct Node { std::string name; long M; std::string x; std::string to; };
struct Result { std::map<std::string, std::string> text; std::map<std::string, int> calls; };
template<class C, class E, class P> static Result run(const std::vector<Node> & graph, long N, const std::vector<std::string> & forget, E encode, P extra) {
    Gpu gpu;
    C ctx; ctx.enc = &gpu;
    std::map<std::string, ggml_tensor *> known;
    std::vector<std::pair<size_t, size_t>> open;        // free memory
    size_t end = 1 << 20;
    Result out;
    auto place = [&](ggml_tensor * t, bool weights) {
        for (auto & o : open) if (!weights && o.second - o.first >= t->alloc) { t->data = (char *) o.first; o.first += GGML_PAD(t->alloc, 256); return; }
        t->data = (char *) end; end += GGML_PAD(t->alloc, 256);
    };
    for (const auto & n : graph) {
        auto * t = new ggml_tensor{n.name, {n.M, N}, {nullptr, nullptr}, nullptr, 0};
        const auto * x = n.x.empty() ? nullptr : known.at(n.x);
        const bool product = n.name[0] == '*';
        if (product) {
            auto * w = new ggml_tensor{"w" + n.name, {x->ne[0], n.M}, {nullptr, nullptr}, nullptr, 0};
            w->alloc = w->ne[1]*w->ne[0]/256*144; place(w, true); known[w->name] = w;
            gpu.memory[(void *) 1].push_back({size_t(w->data), size_t(w->data) + w->alloc, w->name});
            t->src[0] = w;
        }
        t->src[1] = x;
        t->alloc = ggml_nbytes(t) + (product ? extra(t) : 0);
        if (n.to.empty()) place(t, false); else t->data = known.at(n.to)->data;
        known[n.name] = t;
        // As in llama.cpp: a barrier when the operation touches what an earlier one wrote.
        std::vector<Use> mine;
        for (const auto * s : t->src) if (s) mine.push_back({(void *) 1, size_t(s->data), size_t(s->data) + s->alloc, false, ""});
        mine.push_back({(void *) 1, size_t(t->data), size_t(t->data) + t->alloc, true, ""});
        bool clash = false;
        for (const auto & a : ctx.ranges) for (const auto & b : mine) clash |= a.from < b.to && b.from < a.to && (a.write || b.write);
        if (clash) { gpu.uses.clear(); ctx.ranges.clear(); }
        ctx.nodes.push_back(t);
        const auto dst = ggml_metal_get_buffer_id(t);
        if (product) { if (!encode(&ctx, t, int(ctx.nodes.size()) - 1)) fail("the product was refused"); }
        else {
            const std::string text = n.name + "(" + (x ? gpu.read(ggml_metal_get_buffer_id(x), ggml_nbytes(x), n.name) : "") + ")";
            gpu.write(dst, ggml_nbytes(t), text, n.name);
        }
        ctx.ranges.insert(ctx.ranges.end(), mine.begin(), mine.end());
        for (const auto & p : gpu.memory[(void *) 1]) if (p.from == dst.offs) out.text[n.name] = p.text;
        // The allocator gives the memory of the queries, keys and values to later nodes before the attention gate runs.
        for (const auto & f : forget) if (n.name == "'" + f) open.push_back({size_t(known[f]->data), size_t(known[f]->data) + known[f]->alloc});
    }
    out.calls = gpu.calls;
    return out;
}

int main() {
    const std::vector<std::string> free = {"*q", "*k", "*v"};
    const std::vector<Node> layer = {{"norm", 6656, "", ""}, {"*q", 4096, "norm", ""}, {"'*q", 4096, "*q", ""}, {"*k", 1024, "norm", ""}, {"'*k", 1024, "*k", ""}, {"*v", 1024, "norm", ""}, {"'*v", 1024, "*v", ""},
        {"attention", 4096, "'*v", ""}, {"*agate", 4096, "norm", ""}, {"mixed", 4096, "*agate", ""}, {"*o", 6656, "mixed", ""}, {"norm2", 6656, "*o", ""},
        {"*up", 19968, "norm2", ""}, {"*gate", 19968, "norm2", ""}, {"glu", 19968, "*gate", ""}, {"*down", 6656, "glu", ""}, {"norm3", 6656, "*down", ""}, {"*q3", 4096, "norm3", ""}, {"*k3", 1024, "norm3", ""}};
    // Products that nothing holds apart: the second prepares other inputs while the first may still read its own.
    const std::vector<Node> beside = {{"a", 6656, "", ""}, {"b", 1024, "", ""}, {"*a", 1024, "a", ""}, {"*b", 1024, "b", ""}, {"*a2", 1024, "a", ""}, {"*b2", 1024, "b", ""}, {"*b3", 512, "b", ""}};
    // A node writes to the inputs between two products.
    const std::vector<Node> changed = {{"a", 6656, "", ""}, {"*a", 1024, "a", ""}, {"c", 6656, "", ""}, {"set", 6656, "c", "a"}, {"*a2", 1024, "a", ""}, {"*a3", 1024, "a", ""}};
    int number = 0;
    for (const auto * graph : {&layer, &beside, &changed}) {
        for (long N : {128L, 300L, 2048L}) {
            const auto a = run<every::ggml_metal_op>(*graph, N, free, every::mp_muse_encode, every::extra);
            const auto b = run<once::ggml_metal_op>(*graph, N, free, once::mp_muse_encode, once::extra);
            for (const auto & [name, text] : a.text) if (b.text.at(name) != text) fail(name + " is calculated in another way");
            const int before = a.calls.at("kernel_mp_apart_inputs_all"), after = b.calls.at("kernel_mp_apart_inputs_all"), want[] = {4, 4, 2};
            if (after != want[number]) fail("inputs prepared " + std::to_string(after) + " times");
            if (!bad) std::printf("graph %d, %ld tokens: the same calculations, inputs prepared %d times instead of %d, %.1f MB\n", number, N, after, before, scratch_bytes/1e6);
        }
        ++number;
    }
    return bad;
}
