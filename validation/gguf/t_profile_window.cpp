// Copy of t_expert_any_window.cpp with long caches, INT8 tolerance and a CPU error for every reported row.
// Compare sparse attention with the reference build on synthetic inputs.
// window_attention_check save FILE | compare FILE
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct Case { const char * name; int keys, queries, keep; float sharp; bool bias, empty; int kvheads = 2; };
int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    const bool save = !strcmp(argv[1], "save");
    FILE * file = fopen(argv[2], save ? "wb" : "rb");
    auto * gpu = ggml_backend_metal_init();
    if (!file || !gpu) return 1;
    // Every remainder of 4 and 8, short and long, with the hard cases of the original check.
    const Case cases[] = {
        {"4096 of 4096", 4096, 4096, 2048, 1, false, false}, {"4096 of 8192", 8192, 4096, 2048, 1, false, false}, {"4096 of 16384", 16384, 4096, 2048, 1, false, false},
        {"4092 of 16384 sharp", 16384, 4092, 2048, 12, false, false}, {"4096 of 32768", 32768, 4096, 2048, 1, false, false},
        {"2045", 8192, 2045, 2048, 1, false, false}, {"2046 sharp", 8192, 2046, 2048, 12, false, false}, {"2047 very sharp", 4096, 2047, 2048, 60, false, false},
        {"257", 4096, 257, 2048, 1, false, false}, {"259 all keys", 2048, 259, 2048, 2, false, false}, {"1021, odd key count", 5003, 1021, 1100, 3, false, false},
        {"517 empty rows", 4096, 517, 2048, 1, false, true}, {"1023 finite bias", 6000, 1023, 1500, 2, true, false}, {"515 one kv head", 4096, 515, 1200, 1, false, false, 1},
        {"255 falls back", 4096, 255, 2048, 1, false, false},
    };
    for (const auto & c : cases) {
        std::mt19937 rng(5);
        std::normal_distribution<float> normal;
        const int D = 256, heads = 8*c.kvheads;
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, heads, c.queries);
        auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, c.kvheads, c.keys), * v = ggml_dup_tensor(ctx, k);
        auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.keys, c.queries);
        auto * y = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, k, 0, 2, 1, 3), ggml_permute(ctx, v, 0, 2, 1, 3), m, 1/16.f, 0, 0);
        ggml_flash_attn_ext_set_n_kv_max(y, c.keep);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) return 1;
        std::vector<float> a(ggml_nelements(q));
        for (float & f : a) f = normal(rng)*c.sharp;
        ggml_backend_tensor_set(q, a.data(), 0, ggml_nbytes(q));
        std::vector<ggml_fp16_t> h(ggml_nelements(k)), keys;
        for (auto * t : {k, v}) {
            keys.swap(h); h.resize(ggml_nelements(k));
            for (auto & f : h) f = ggml_fp32_to_fp16(normal(rng));
            ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
        }
        // Blocks of four keys, picked by a lasting preference plus noise, as real queries do.
        std::vector<ggml_fp16_t> mask(ggml_nelements(m), ggml_fp32_to_fp16(-INFINITY));
        const int blocks = c.keys/4;
        std::vector<float> liked(blocks);
        std::vector<std::pair<float, int>> rank(blocks);
        for (float & f : liked) f = normal(rng);
        for (int n = 0; n < c.queries; ++n) {
            if (c.empty && n % 7 == 3) continue;
            for (int b = 0; b < blocks; ++b) rank[b] = {liked[b] + normal(rng), b};
            const int take = std::min(blocks, c.keep/4);
            std::nth_element(rank.begin(), rank.begin() + take - 1, rank.end(), std::greater<>());
            for (int i = 0; i < take; ++i) for (int j = 0; j < 4; ++j)
                mask[size_t(n)*c.keys + rank[i].second*4 + j] = ggml_fp32_to_fp16(c.bias ? 3*normal(rng) : 0.f);
        }
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        double best = 1e9;
        for (int i = 0; i < 8; ++i) {
            const auto t = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return 1;
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        }
        std::vector<float> out(ggml_nelements(y)), ref(out.size());
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        double err = 0, sum = 0, worst = 0;
        size_t odd = 0;
        for (float f : out) odd += !std::isfinite(f);
        if (save) fwrite(out.data(), sizeof(float), out.size(), file);
        else {
            if (fread(ref.data(), sizeof(float), ref.size(), file) != ref.size()) return 1;
            for (size_t i = 0; i < out.size(); ++i) {
                const double d = double(out[i]) - ref[i];
                err += d*d; sum += double(ref[i])*ref[i]; worst = std::max(worst, std::abs(d));
            }
        }
        // Name the first wrong rows: a fault often touches few of them.
        int bad = 0;
        for (size_t r = 0; !save && r < out.size()/D; ++r) {
            double e = 0, t = 0;
            for (int d = 0; d < D; ++d) { const double x = out[r*D + d], y0 = ref[r*D + d]; e += (x - y0)*(x - y0); t += y0*y0; }
            if (e <= 4e-4*t) continue;
            if (++bad <= 2) {
                const size_t n = r/heads;
                int live = 0, first = -1;
                for (int i = 0; i < c.keys; ++i) if (mask[n*c.keys + i] != ggml_fp32_to_fp16(-INFINITY)) { ++live; if (first < 0) first = i; }
                // Settle it in double precision on the CPU. keys and h now hold K and V.
                const size_t g = r%heads/8;
                std::vector<double> w(c.keys, 0), truth(D, 0);
                double top = -1e300, total = 0, mine = 0, theirs = 0;
                for (int pass = 0; pass < 2; ++pass) for (int i = 0; i < c.keys; ++i) {
                    const float b = ggml_fp16_to_fp32(mask[n*c.keys + i]);
                    if (b < -1e30f) continue;
                    if (!pass) {
                        w[i] = b;
                        for (int d = 0; d < D; ++d) w[i] += double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(a[r*D + d])))*ggml_fp16_to_fp32(keys[(size_t(i)*c.kvheads + g)*D + d])/16;
                        top = std::max(top, w[i]);
                    } else {
                        const double p = std::exp(w[i] - top);
                        total += p;
                        for (int d = 0; d < D; ++d) truth[d] += p*ggml_fp16_to_fp32(h[(size_t(i)*c.kvheads + g)*D + d]);
                    }
                }
                for (int d = 0; d < D; ++d) { const double x = truth[d]/total; mine += std::pow(out[r*D + d] - x, 2); theirs += std::pow(ref[r*D + d] - x, 2); }
                printf("  query %zu head %zu error %.3f live %d first %d | against the CPU: this build %.5f reference %.5f\n", n, r%heads, std::sqrt(e/(t + 1e-30)), live, first, std::sqrt(mine), std::sqrt(theirs));
                // Which cache row explains the difference?
                int who = -1; double most = 0;
                for (int i = 0; i < c.keys; ++i) { double x = 0; for (int d = 0; d < D; ++d) x += (out[r*D + d] - truth[d]/total)*ggml_fp16_to_fp32(h[(size_t(i)*c.kvheads + g)*D + d])/D; if (std::abs(x) > std::abs(most)) { most = x; who = i; } }
                int slot = 0; bool chosen[8] = {};
                for (int i = 0; i <= who; ++i) { bool any = false; for (size_t z = n/4*4; z < std::min<size_t>(n/4*4 + 4, c.queries); ++z) { const bool on = mask[z*c.keys + i] != ggml_fp32_to_fp16(-INFINITY); any |= on; if (i == who) chosen[z%4] = on; } slot += any && i < who; }
                printf("    row %d, list slot %d, extra weight %.3f, score %.2f of top %.2f, picked by %d%d%d%d\n", who, slot, most, w[who], top, chosen[0], chosen[1], chosen[2], chosen[3]);
            }
        }
        int zero = 0;
        for (int n = 0; n < c.queries; ++n) zero += mask[size_t(n)*c.keys] != ggml_fp32_to_fp16(-INFINITY);
        if (bad) printf("  queries selecting row 0: %d\n", zero);
        if (bad) printf("  wrong rows %d of %zu\n", bad, out.size()/D);
        printf("%-22s %.3f ms  relative %.7f  worst %.6f  not finite %zu%s\n", c.name, best, sum ? std::sqrt(err/sum) : 0., worst, odd,
               !save && !memcmp(out.data(), ref.data(), out.size()*4) ? "  identical" : "");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(gpu);
    fclose(file);
}
