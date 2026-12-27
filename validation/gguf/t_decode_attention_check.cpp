// Sparse attention for 1 to 8 query rows against double precision, all outputs.
// usage: check [rounds]   Links the ggml-metal library under test.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
struct Case { const char * name; int keys, queries, keep; float sharp; bool bias, empty; int kvheads = 2; };
int main(int argc, char ** argv) {
    const int rounds = argc > 1 ? atoi(argv[1]) : 40, D = 256, COPIES = 8;
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    const Case cases[] = {{"w1", 16640, 1, 2051, 1, false, false}, {"w2", 16640, 2, 2051, 1, false, false}, {"w3 32K", 33024, 3, 2051, 1, false, false},
        {"w4", 16640, 4, 2051, 1, false, false}, {"w4 32K", 33024, 4, 2051, 1, false, false}, {"w5", 16640, 5, 2051, 1, false, false}, {"w6", 16640, 6, 2051, 1, false, false},
        {"w7", 16640, 7, 2051, 1, false, false}, {"w8", 16640, 8, 2051, 1, false, false}, {"w8 32K", 33024, 8, 2051, 1, false, false}, {"w8 sharp", 16640, 8, 2051, 12, false, false},
        {"w8 very sharp", 16640, 8, 2051, 60, false, false}, {"w8 finite bias", 6000, 8, 1500, 2, true, false}, {"w8 empty rows", 4096, 8, 2048, 1, false, true},
        {"w8 odd keys", 5003, 8, 1100, 3, false, false}, {"w8 all keys", 2048, 8, 2048, 2, false, false}, {"w8 one kv head", 4096, 8, 1200, 1, false, false, 1}, {"w4 four kv heads", 4096, 4, 1200, 1, false, false, 4}};
    for (const auto & c : cases) {
        std::mt19937 rng(5); std::normal_distribution<float> normal;
        const int heads = 8*c.kvheads;
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        auto * graph = ggml_new_graph(ctx);
        auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, c.kvheads, c.keys), * v = ggml_dup_tensor(ctx, k);
        auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.keys, c.queries);
        std::vector<ggml_tensor *> qs, ys;
        for (int i = 0; i < COPIES; ++i) {
            qs.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, heads, c.queries));
            auto * y = ggml_flash_attn_ext(ctx, ggml_permute(ctx, qs[i], 0, 2, 1, 3), ggml_permute(ctx, k, 0, 2, 1, 3), ggml_permute(ctx, v, 0, 2, 1, 3), m, 1/16.f, 0, 0);
            ggml_flash_attn_ext_set_n_kv_max(y, c.keep);
            ggml_build_forward_expand(graph, y); ys.push_back(y);
        }
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) return 1;
        std::vector<std::vector<float>> q(COPIES);
        for (int i = 0; i < COPIES; ++i) { q[i].resize(ggml_nelements(qs[i])); for (float & f : q[i]) f = normal(rng)*c.sharp; ggml_backend_tensor_set(qs[i], q[i].data(), 0, ggml_nbytes(qs[i])); }
        std::vector<ggml_fp16_t> kv[2];
        for (int t = 0; t < 2; ++t) { kv[t].resize(ggml_nelements(k)); for (auto & f : kv[t]) f = ggml_fp32_to_fp16(normal(rng)); ggml_backend_tensor_set(t ? v : k, kv[t].data(), 0, ggml_nbytes(k)); }
        std::vector<float> fk(kv[0].size()), fv(fk.size());
        ggml_fp16_to_fp32_row(kv[0].data(), fk.data(), fk.size()); ggml_fp16_to_fp32_row(kv[1].data(), fv.data(), fv.size());
        const auto off = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> mask(ggml_nelements(m), off);
        const int blocks = c.keys/4; std::vector<float> liked(blocks); for (float & f : liked) f = normal(rng);
        for (int n = 0; n < c.queries; ++n) {
            if (c.empty && n % 3 == 1) continue;
            std::vector<std::pair<float, int>> rank(blocks); for (int b = 0; b < blocks; ++b) rank[b] = {liked[b] + normal(rng), b};
            const int take = std::min(blocks, c.keep/4); std::nth_element(rank.begin(), rank.begin() + take - 1, rank.end(), std::greater<>());
            for (int i = 0; i < take; ++i) for (int j = 0; j < 4; ++j) mask[size_t(n)*c.keys + rank[i].second*4 + j] = ggml_fp32_to_fp16(c.bias ? 3*normal(rng) : 0.f);
        }
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
        std::vector<double> times;
        for (int i = 0; i < rounds; ++i) {
            const auto t = ggml_time_us();
            if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return 1;
            times.push_back(double(ggml_time_us() - t)/COPIES);
        }
        std::sort(times.begin(), times.end());
        std::vector<double> err(COPIES), all(COPIES), worst(COPIES); std::vector<std::thread> pool; std::vector<int> odd(COPIES);
        for (int i = 0; i < COPIES; ++i) pool.emplace_back([&, i] {
            std::vector<float> out(ggml_nelements(ys[i])); ggml_backend_tensor_get(ys[i], out.data(), 0, ggml_nbytes(ys[i]));
            std::vector<double> w(c.keys), truth(D);
            for (int n = 0; n < c.queries; ++n) for (int h = 0; h < heads; ++h) {
                double top = -INFINITY, sum = 0; std::fill(truth.begin(), truth.end(), 0.);
                const float * x = &q[i][(size_t(n)*heads + h)*D];
                for (int e = 0; e < c.keys; ++e) { const auto b = mask[size_t(n)*c.keys + e]; w[e] = -INFINITY; if (b == off) continue;
                    double s = 0; const float * y = &fk[(size_t(e)*c.kvheads + h/8)*D]; for (int d = 0; d < D; ++d) s += double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(x[d])))*y[d];
                    w[e] = s/16 + ggml_fp16_to_fp32(b); top = std::max(top, w[e]); }
                for (int e = 0; e < c.keys; ++e) if (std::isfinite(w[e])) { const double p = std::exp(w[e] - top); sum += p; const float * y = &fv[(size_t(e)*c.kvheads + h/8)*D]; for (int d = 0; d < D; ++d) truth[d] += p*y[d]; }
                for (int d = 0; d < D; ++d) { const double t = sum ? truth[d]/sum : 0, o = out[(size_t(n)*heads + h)*D + d]; if (!std::isfinite(o)) ++odd[i]; err[i] += (o - t)*(o - t); all[i] += t*t; worst[i] = std::max(worst[i], std::abs(o - t)); }
            } });
        for (auto & t : pool) t.join();
        double e = 0, a = 0, z = 0; int bad = 0; for (int i = 0; i < COPIES; ++i) { e += err[i]; a += all[i]; z = std::max(z, worst[i]); bad += odd[i]; }
        printf("%-18s %7.1f us per op  relative %.1e  worst %.1e  not finite %d\n", c.name, times[times.size()/2], std::sqrt(e/a), z, bad); fflush(stdout);
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }
    ggml_backend_free(gpu);
}
