// Every output of the recurrent update and the sparse index on hard synthetic cases, against FP64 on the CPU.
// t_prompt_ops [BUILDNAME]. Run it with each build's libraries and compare the errors. Set the audit mode to see which kernel ran.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <thread>
#include <vector>
typedef std::vector<float> Vec;
static void spread(int n, const std::function<void(int)> & f) {
    std::atomic<int> next{0};
    std::vector<std::thread> all;
    for (int i = 0; i < 12; ++i) all.emplace_back([&] { for (int j; (j = next++) < n;) f(j); });
    for (auto & t : all) t.join();
}
struct Error {
    double sum = 0, all = 0, worst = 0; size_t odd = 0, n = 0;
    void row(const float * got, const double * want, int d) {
        double e = 0, s = 0;
        for (int i = 0; i < d; ++i) {
            ++n;
            if (std::isinf(want[i])) { odd += got[i] != want[i]; continue; }
            if (!std::isfinite(got[i])) { ++odd; continue; }
            e += (got[i] - want[i])*(got[i] - want[i]); s += want[i]*want[i];
        }
        sum += e; all += s;
        if (s > 0) worst = std::max(worst, std::sqrt(e/s));
    }
    void print(const char * what) { printf("   %s error %.3g worst row %.3g wrong or not finite %zu of %zu", what, std::sqrt(sum/std::max(all, 1e-300)), worst, odd, n); }
};
int main() {
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    std::normal_distribution<float> normal;
    struct Delta { const char * name; int T, KH, pend, rep; float decay, open; int same; float size; };
    // decay: mean of log(-gate), 99 means no decay. open: beta logit. same: tokens share this many keys, 0 = all differ.
    for (const Delta & c : { Delta{"plain", 2048, 16, 4, 0, -4, 0, 0, 1}, {"replay 3", 2048, 16, 4, 3, -4, 0, 0, 1}, {"272 tokens", 272, 16, 4, 1, -4, 0, 0, 1},
                             {"odd length", 2050, 16, 4, 0, -4, 0, 0, 1}, {"no decay, full writes", 2048, 16, 4, 0, 99, 40, 0, 1}, {"no decay, one key", 2048, 16, 4, 2, 99, 40, 1, 1},
                             {"no decay, 20 keys", 2048, 16, 4, 0, 99, 3, 20, 1}, {"strong decay", 2048, 16, 4, 0, 4, 0, 0, 1}, {"no writes", 1024, 16, 4, 0, -4, -200, 0, 1},
                             {"32 key heads", 1024, 32, 4, 4, -4, 0, 0, 1}, {"values 1000 times larger", 1024, 16, 4, 0, -4, 0, 0, 1000}, {"tiny values", 1024, 16, 4, 0, -4, 0, 0, 1e-12f} }) {
        const int D = 128, H = 32, T = c.T, KH = c.KH, P = c.pend;
        std::mt19937 rng(11);
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        ggml_tensor * t[10] = { ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, KH, T, 1), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, KH, T, 1), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T, 1),
            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, 1), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, 1), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, D, H, 1),
            ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, KH, P, 1), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, P, 1), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, 2*P, 1), ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) };
        auto * y = ggml_gated_delta_net_ext(ctx, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], false);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        Vec x[9];
        for (int i = 0; i < 9; ++i) x[i].resize(ggml_nelements(t[i]));
        auto keys = [&](Vec & out, int n, int same) {
            for (int s = 0; s < n; ++s) for (int h = 0; h < KH; ++h) {
                float * p = &out[(size_t(s)*KH + h)*D];
                if (same && s >= same) { std::copy_n(&out[(size_t(s % same)*KH + h)*D], D, p); continue; }
                double z = 0;
                for (int i = 0; i < D; ++i) { p[i] = normal(rng); z += p[i]*p[i]; }
                for (int i = 0; i < D; ++i) p[i] /= std::sqrt(z);
            }
        };
        keys(x[0], T, 0); keys(x[1], T, c.same); keys(x[6], P, 0);
        auto gate = [&] { return c.decay == 99 ? 0.f : -std::exp(c.decay + 1.5f*normal(rng)); };
        auto beta = [&] { return 1/(1 + std::exp(-c.open - 1.5f*normal(rng))); };
        for (auto & f : x[2]) f = normal(rng)*c.size;
        for (auto & f : x[7]) f = normal(rng)*c.size;
        for (auto & f : x[3]) f = gate();
        for (auto & f : x[4]) f = beta();
        for (auto & f : x[5]) f = 0.1f*normal(rng)*c.size;
        for (int i = 0; i < 2*P*H; ++i) x[8][i] = i < P*H ? gate() : beta();
        for (int i = 0; i < 9; ++i) ggml_backend_tensor_set(t[i], x[i].data(), 0, ggml_nbytes(t[i]));
        ggml_backend_tensor_set(t[9], &c.rep, 0, 4);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return 1;
        Vec out(ggml_nelements(y));
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        std::vector<Error> eo(H), es(H);
        spread(H, [&](int h) {
            std::vector<double> S(D*D), w(D);
            for (int i = 0; i < D*D; ++i) S[i] = x[5][size_t(h)*D*D + i];
            for (int s = -c.rep; s < T; ++s) {
                const bool old = s < 0;
                const int at = old ? s + c.rep : s;
                const float * k = &x[old ? 6 : 1][(size_t(at)*KH + h%KH)*D], * v = &x[old ? 7 : 2][(size_t(at)*H + h)*D], * q = old ? k : &x[0][(size_t(at)*KH + h%KH)*D];
                const double g = std::exp(double(old ? x[8][at*H + h] : x[3][at*H + h])), b = old ? x[8][(P + at)*H + h] : x[4][at*H + h];
                for (int r = 0; r < D; ++r) {
                    double * p = &S[r*D], z = 0, o = 0;
                    for (int i = 0; i < D; ++i) { p[i] *= g; z += p[i]*k[i]; }
                    z = (v[r] - z)*b;
                    for (int i = 0; i < D; ++i) { p[i] += z*k[i]; o += p[i]*q[i]; }
                    w[r] = o/std::sqrt(128.);
                }
                if (!old) eo[h].row(&out[(size_t(s)*H + h)*D], w.data(), D);
            }
            for (int r = 0; r < D; ++r) es[h].row(&out[size_t(T)*H*D + (size_t(h)*D + r)*D], &S[r*D], D);
        });
        for (auto * e : {&eo, &es}) for (int h = 1; h < H; ++h) { auto & a = (*e)[0], & b = (*e)[h]; a.sum += b.sum; a.all += b.all; a.odd += b.odd; a.n += b.n; a.worst = std::max(a.worst, b.worst); }
        printf("delta %-26s", c.name); eo[0].print("output"); es[0].print("state"); printf("\n"); fflush(stdout);
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }
    struct Index { const char * name; int keys, tokens, heads; float size; bool holes, minus; };
    for (const Index & c : { Index{"plain", 4096, 2048, 4, 1, false, false}, {"masked", 5003, 2048, 4, 1, true, false}, {"300 keys 257 tokens", 300, 257, 4, 1, true, false}, {"one head", 1088, 1024, 1, 1, false, false},
                             {"negative weights", 1088, 1024, 4, 1, false, true}, {"large queries", 1088, 1024, 4, 40, false, false}, {"16384 keys", 16384, 2048, 4, 1, true, false} }) {
        const int D = 128;
        std::mt19937 rng(13);
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, c.heads, c.tokens, 1), * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, c.keys, 1);
        auto * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.heads, c.tokens, 1, 1), * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.keys, c.tokens, 1, 1);
        auto * y = ggml_lightning_indexer(ctx, q, k, w, m);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        Vec a(ggml_nelements(q)), b(ggml_nelements(k)), s(ggml_nelements(w));
        for (auto & f : a) f = normal(rng)*c.size;
        for (auto & f : b) f = normal(rng);
        for (auto & f : s) f = std::abs(normal(rng))*(c.minus && rng()%2 ? -0.1f : 0.1f);
        std::vector<ggml_fp16_t> mask(ggml_nelements(m));
        for (auto & f : mask) f = ggml_fp32_to_fp16(c.holes && rng()%3 == 0 ? -INFINITY : 0.f);
        ggml_backend_tensor_set(q, a.data(), 0, ggml_nbytes(q)); ggml_backend_tensor_set(k, b.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(w, s.data(), 0, ggml_nbytes(w)); ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return 1;
        Vec out(ggml_nelements(y));
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        std::vector<Error> e(c.tokens);
        spread(c.tokens, [&](int t) {
            std::vector<double> want(c.keys);
            for (int i = 0; i < c.keys; ++i) {
                double sum = 0;
                for (int h = 0; h < c.heads; ++h) {
                    double z = 0;
                    for (int d = 0; d < D; ++d) z += double(a[(size_t(t)*c.heads + h)*D + d])*b[size_t(i)*D + d];
                    sum += std::max(z, 0.)*s[size_t(t)*c.heads + h];
                }
                want[i] = sum + ggml_fp16_to_fp32(mask[size_t(t)*c.keys + i]);
            }
            e[t].row(&out[size_t(t)*c.keys], want.data(), c.keys);
        });
        for (int t = 1; t < c.tokens; ++t) { e[0].sum += e[t].sum; e[0].all += e[t].all; e[0].odd += e[t].odd; e[0].n += e[t].n; e[0].worst = std::max(e[0].worst, e[t].worst); }
        printf("index %-26s", c.name); e[0].print("scores"); printf("\n"); fflush(stdout);
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }
    ggml_backend_free(gpu);
}
