// The three prompt operations of build_t_exact_prompt on synthetic inputs at every edge of their rules, bit for bit against a reference build.
// t_exact_ops save FILE | compare FILE     Same program and inputs, other libraries.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
typedef std::vector<float> Vec;
static ggml_backend_t gpu; static FILE * file; static bool save; static int wrong, cases;
static std::mt19937 rng; static std::normal_distribution<float> normal;
static ggml_tensor * f32(ggml_context * c, int a, int b, int d, int e) { return ggml_new_tensor_4d(c, GGML_TYPE_F32, a, b, d, e); }
static void put(ggml_tensor * t, const Vec & x) { ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t)); }
static bool run(const char * kind, const char * name, ggml_context * ctx, std::vector<ggml_tensor *> outs, size_t holes = 0) {
    auto * graph = ggml_new_graph(ctx);
    for (auto * t : outs) ggml_build_forward_expand(graph, t);
    double best = 1e9;
    Vec all;
    size_t unstable = 0;
    for (int i = 0; i < 3; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return false;
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        Vec now;
        for (auto * t : outs) { const size_t n = now.size(); now.resize(n + ggml_nelements(t)); ggml_backend_tensor_get(t, now.data() + n, 0, ggml_nbytes(t)); }
        if (i) unstable += memcmp(now.data(), all.data(), now.size()*4) != 0;
        all.swap(now);
    }
    size_t bad = 0, odd = 0, first = 0;
    for (float f : all) odd += std::isnan(f);
    if (save) fwrite(all.data(), 4, all.size(), file);
    else {
        Vec ref(all.size());
        if (fread(ref.data(), 4, ref.size(), file) != ref.size()) return false;
        for (size_t i = 0; i < all.size(); ++i) if (memcmp(&all[i], &ref[i], 4)) { if (!bad++) first = i; }
    }
    ++cases; wrong += bad || unstable;
    printf("%-9s %-34s %8.3f ms  values %zu  NaN %zu  %s", kind, name, best, all.size(), odd, save ? "saved" : bad ? "DIFFERENT" : "identical");
    if (bad) printf(" %zu, first at %zu", bad, first);
    if (unstable) printf("  NOT REPEATABLE");
    printf("\n"); fflush(stdout);
    return true;
}
static bool attention() {
    struct Case { const char * name; int keys, queries, keep; float sharp; bool bias, empty; int kvheads = 2; int vary = 0; };
    const Case list[] = {
        {"255 (old kernel)", 4096, 255, 2048, 1, false, false}, {"256", 4096, 256, 2048, 1, false, false}, {"257", 4096, 257, 2048, 1, false, false},
        {"1023", 4096, 1023, 2048, 1, false, false}, {"1024", 4096, 1024, 2048, 1, false, false}, {"1025", 4096, 1025, 2048, 1, false, false},
        {"4096 of 16384", 16384, 4096, 2048, 1, false, false}, {"4092 of 16384 sharp", 16384, 4092, 2048, 12, false, false}, {"2047 very sharp", 4096, 2047, 2048, 60, false, false},
        {"4096 of 32768", 32768, 4096, 2048, 1, false, false}, {"259 all of 2048 keys", 2048, 259, 2048, 2, false, false}, {"1021 odd key count", 5003, 1021, 1100, 3, false, false},
        {"517 empty rows", 4096, 517, 2048, 1, false, true}, {"1023 finite bias", 6000, 1023, 1500, 2, true, false}, {"515 one kv head", 4096, 515, 1200, 1, false, false, 1},
        {"513 list lengths 0 to 2048", 8192, 513, 2048, 1, false, false, 2, 1}, {"300 long lists 4096", 9000, 300, 4096, 1, false, false}, {"260 lists 7777, bias", 9001, 260, 7777, 2, true, true, 2, 1},
        {"1025 four kv heads", 4096, 1025, 1024, 1, false, true, 4},
    };
    for (const auto & c : list) {
        rng.seed(5); normal.reset();
        const int D = 256, heads = 8*c.kvheads;
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, heads, c.queries);
        auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, c.kvheads, c.keys), * v = ggml_dup_tensor(ctx, k);
        auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.keys, c.queries);
        auto * y = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, k, 0, 2, 1, 3), ggml_permute(ctx, v, 0, 2, 1, 3), m, 1/16.f, 0, 0);
        ggml_flash_attn_ext_set_n_kv_max(y, c.keep);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) return false;
        Vec a(ggml_nelements(q));
        for (float & f : a) f = normal(rng)*c.sharp;
        put(q, a);
        std::vector<ggml_fp16_t> h(ggml_nelements(k)), mask(ggml_nelements(m), ggml_fp32_to_fp16(-INFINITY));
        for (auto * t : {k, v}) { for (auto & f : h) f = ggml_fp32_to_fp16(normal(rng)); ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t)); }
        std::vector<int> order(c.keys);
        for (int i = 0; i < c.keys; ++i) order[i] = i;
        for (int n = 0; n < c.queries; ++n) {
            if (c.empty && n % 7 == 3) continue;
            const int take = std::min(c.keys, c.vary ? n*7919 % (c.keep + 1) : c.keep);
            for (int i = 0; i < take; ++i) { std::swap(order[i], order[i + rng() % (c.keys - i)]); mask[size_t(n)*c.keys + order[i]] = ggml_fp32_to_fp16(c.bias ? 3*normal(rng) : 0.f); }
        }
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
        if (!run("attention", c.name, ctx, {y})) return false;
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }
    return true;
}
static bool delta() {
    // pend < 0: without replay. shift: every input starts four bytes into its buffer. cache: the state goes to a view of another tensor.
    struct Case { const char * name; int T, KH, pend, rep, seqs; bool keep, shift, cache; float size = 1, decay = -4; };
    const Case list[] = {
        {"1023 (old kernel)", 1023, 16, 4, 0, 1, false, false, false}, {"1024", 1024, 16, 4, 0, 1, false, false, false}, {"1025 replay 3", 1025, 16, 4, 3, 1, false, false, false},
        {"4096 replay 1", 4096, 16, 4, 1, 1, false, false, false}, {"4092", 4092, 16, 4, 0, 1, false, false, false}, {"2047 no replay input", 2047, 16, -1, 0, 1, false, false, false},
        {"1026 keep, replay 2", 1026, 16, 4, 2, 1, true, false, false}, {"1024 keep, replay 0", 1024, 16, 4, 0, 1, true, false, false}, {"1500 odd offsets, replay 4", 1500, 16, 4, 4, 1, false, true, false},
        {"1100 three sequences", 1100, 16, 4, 1, 3, false, false, false}, {"1100 32 key heads", 1100, 32, 4, 4, 1, false, false, false}, {"2048 state to cache, replay 3", 2048, 16, 4, 3, 1, false, false, true},
        {"2048 keep, state to cache", 2048, 16, 4, 2, 1, true, false, true}, {"1024 tiny", 1024, 16, 4, 0, 1, false, false, false, 1e-12f}, {"1024 large", 1024, 16, 4, 0, 1, false, false, false, 1000, 4}, {"257", 257, 16, 4, 1, 1, false, false, false},
    };
    for (const auto & c : list) {
        rng.seed(11); normal.reset();
        const int D = 128, H = 32, T = c.T, KH = c.KH, P = std::max(c.pend, 1), B = c.seqs;
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        const int shape[9][4] = {{D, KH, T, B}, {D, KH, T, B}, {D, H, T, B}, {1, H, T, B}, {1, H, T, B}, {D, D, H, B}, {D, KH, P, B}, {D, H, P, B}, {1, H, 2*P, B}};
        ggml_tensor * room[9], * t[9];
        for (int i = 0; i < 9; ++i) {
            const int * s = shape[i];
            room[i] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, int64_t(s[0])*s[1]*s[2]*s[3] + 1);
            t[i] = ggml_view_4d(ctx, room[i], s[0], s[1], s[2], s[3], 4ull*s[0], 4ull*s[0]*s[1], 4ull*s[0]*s[1]*s[2], c.shift && i != 3 && i != 4 && i != 5 ? 4 : 0);
        }
        auto * n = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        const bool pend = c.pend > 0;
        auto * y = ggml_gated_delta_net_ext(ctx, t[0], t[1], t[2], t[3], t[4], t[5], pend ? t[6] : nullptr, pend ? t[7] : nullptr, pend ? t[8] : nullptr, pend ? n : nullptr, c.keep);
        std::vector<ggml_tensor *> outs = {y};
        ggml_tensor * cache = nullptr;
        if (c.cache) {
            cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D*D*H, B);
            auto * state = ggml_view_1d(ctx, y, int64_t(D)*D*H*B, 4ull*D*H*T*B);
            outs = {ggml_view_1d(ctx, y, int64_t(D)*H*T*B, 0), ggml_cpy(ctx, state, ggml_view_1d(ctx, cache, int64_t(D)*D*H*B, 0))};
        }
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) return false;
        for (int i = 0; i < 9; ++i) {
            Vec x(ggml_nelements(room[i]));
            const bool gate = i == 3, beta = i == 4, both = i == 8;
            for (size_t j = 0; j < x.size(); ++j) {
                const float z = normal(rng);
                const bool g = gate || (both && (j/(H*P)) % 2 == 0);
                x[j] = g ? -std::exp(c.decay + 1.5f*z) : beta || both ? 1/(1 + std::exp(-1.5f*z)) : i == 0 || i == 1 || i == 6 ? z*0.0884f : i == 5 ? 0.1f*z*c.size : z*c.size;
            }
            put(room[i], x);
        }
        std::vector<int> rep(B);
        for (int i = 0; i < B; ++i) rep[i] = (c.rep + i) % 5;
        ggml_backend_tensor_set(n, rep.data(), 0, 4*B);
        if (!run("delta", c.name, ctx, outs)) return false;
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }
    return true;
}
static bool index() {
    struct Case { const char * name; int keys, tokens, heads; float size; bool holes, minus; int streams = 1; bool finite = false; };
    const Case list[] = {
        {"4160 x 4096", 4160, 4096, 4, 1, true, false}, {"1088 x 1023", 1088, 1023, 4, 1, true, false}, {"1088 x 1025 minus", 1088, 1025, 4, 1, false, true}, {"300 x 257", 300, 257, 4, 1, true, true},
        {"5003 x 4092", 5003, 4092, 4, 1, true, false}, {"65 x 1", 65, 1, 4, 1, false, false}, {"64 x 3", 64, 3, 4, 1, false, false}, {"one head", 1088, 1024, 1, 1, false, false}, {"six heads", 1088, 1024, 6, 1, false, false},
        {"large, overflows half", 1088, 1024, 4, 40000, false, false}, {"finite mask", 1088, 1024, 4, 1, true, true, 1, true}, {"two streams", 1088, 1025, 4, 1, true, false, 2}, {"16384 x 2048", 16384, 2048, 4, 1, true, false},
    };
    for (const auto & c : list) {
        rng.seed(13); normal.reset();
        const int D = 128;
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        auto * q = f32(ctx, D, c.heads, c.tokens, c.streams), * k = f32(ctx, D, 1, c.keys, c.streams), * w = f32(ctx, c.heads, c.tokens, 1, c.streams);
        auto * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.keys, c.tokens, 1, 1);
        auto * y = ggml_lightning_indexer(ctx, q, k, w, m);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) return false;
        Vec a(ggml_nelements(q)), b(ggml_nelements(k)), s(ggml_nelements(w));
        for (auto & f : a) f = normal(rng)*c.size;
        for (auto & f : b) f = normal(rng);
        for (auto & f : s) f = std::abs(normal(rng))*(c.minus && rng()%2 ? -0.1f : 0.1f);
        std::vector<ggml_fp16_t> mask(ggml_nelements(m));
        for (auto & f : mask) { const unsigned z = rng()%30; f = ggml_fp32_to_fp16(c.holes && z < 10 ? -INFINITY : c.finite && z == 11 ? -0.5f : 0.f); }
        put(q, a); put(k, b); put(w, s); ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
        if (!run("index", c.name, ctx, {y})) return false;
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }
    return true;
}
int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    save = !strcmp(argv[1], "save"); file = fopen(argv[2], save ? "wb" : "rb"); gpu = ggml_backend_metal_init();
    if (!file || !gpu) return 1;
    const bool done = attention() && delta() && index();
    printf("%s: %d cases, %d with a difference\n", done ? "complete" : "STOPPED", cases, wrong);
    fclose(file); ggml_backend_free(gpu);
    return done ? 0 : 1;
}
