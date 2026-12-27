// Hard cases for the optional prompt kernels, judged against double precision on the CPU.
// t_quality_ops attention | uneven | int8     (run once per build, no reference file needed)
#import <Metal/Metal.h>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
static float half(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }
static double rel(double e, double t) { return t ? std::sqrt(e/t) : std::sqrt(e); }

enum Trend { FLAT, RISE, SLOW, FALL, SPIKES };
struct Case { const char * name; int keys, queries, keep; float sharp; int kvheads = 2, group = 8; Trend trend = FLAT; bool cache = true, block = false; float bias = 0; float qsize = 1; };
static int attention(ggml_backend_t gpu, bool odd_counts) {
    const std::vector<Case> round = {
        {"scattered rows 40960", 40960, 256, 2048, 1}, {"scattered rows 16384", 16384, 2048, 2048, 2}, {"keep 4096", 16384, 512, 4096, 2},
        {"rising scores", 8192, 256, 2048, 1, 2, 8, RISE}, {"slowly rising", 8192, 256, 2048, 1, 2, 8, SLOW}, {"falling scores", 8192, 256, 2048, 1, 2, 8, FALL},
        {"late spikes", 8192, 256, 2048, 1, 2, 8, SPIKES}, {"4 kv heads", 8192, 512, 2048, 2, 4}, {"16 heads per kv", 4096, 512, 2048, 1, 1, 16},
        {"flat cache layout", 8192, 512, 2048, 2, 2, 8, FLAT, false}, {"partial tile", 1028, 256, 1028, 2, 2, 8, FLAT, true, true},
        {"264 queries", 4100, 264, 1500, 2}, {"4096 queries", 8192, 4096, 2048, 1}, {"huge bias", 8192, 256, 2048, 1, 2, 8, FLAT, true, false, 60000},
        {"small bias", 8192, 256, 2048, 1, 2, 8, FLAT, true, false, 8}, {"query overflow", 4096, 256, 1024, 1, 2, 8, FLAT, true, false, 0, 1e7f},
    };
    // Token counts that leave 1, 2 or 3 queries after the windows of four.
    const std::vector<Case> uneven = {
        {"257 scattered 40960", 40960, 257, 2048, 1}, {"259 scattered 40960", 40960, 259, 2048, 1}, {"2047 of 16384", 16384, 2047, 2048, 2}, {"4095 of 8192", 8192, 4095, 2048, 1},
        {"514 keep 4096", 16384, 514, 4096, 2}, {"257 rising", 8192, 257, 2048, 1, 2, 8, RISE}, {"258 slowly rising", 8192, 258, 2048, 1, 2, 8, SLOW}, {"259 falling", 8192, 259, 2048, 1, 2, 8, FALL},
        {"257 late spikes", 8192, 257, 2048, 1, 2, 8, SPIKES}, {"513 4 kv heads", 8192, 513, 2048, 2, 4}, {"515 16 heads per kv", 4096, 515, 2048, 1, 1, 16}, {"513 flat cache", 8192, 513, 2048, 2, 2, 8, FLAT, false},
        {"259 partial tile", 1028, 259, 1028, 2, 2, 8, FLAT, true, true}, {"257 one key each", 4096, 257, 1, 1}, {"259 huge bias", 8192, 259, 2048, 1, 2, 8, FLAT, true, false, 60000},
        {"260 is round for 4", 8192, 260, 2048, 1}, {"255 below the limit", 8192, 255, 2048, 1},
    };
    for (const auto & c : odd_counts ? uneven : round) {
        std::mt19937 rng(9);
        std::normal_distribution<float> normal;
        const int D = 256, heads = c.group*c.kvheads;
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, heads, c.queries);
        auto * k = c.cache ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, c.kvheads, c.keys) : ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, c.keys, c.kvheads);
        auto * v = ggml_dup_tensor(ctx, k);
        auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.keys, c.queries);
        auto order = [&](ggml_tensor * t) { return c.cache ? ggml_permute(ctx, t, 0, 2, 1, 3) : t; };
        auto * y = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), order(k), order(v), m, 1/16.f, 0, 0);
        ggml_flash_attn_ext_set_n_kv_max(y, c.keep);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) return 1;
        auto at = [&](int row, int g) { return (c.cache ? size_t(row)*c.kvheads + g : size_t(g)*c.keys + row)*D; };
        std::vector<float> a(ggml_nelements(q)), K(ggml_nelements(k)), V(K.size());
        // Channel 0 carries the trend: every query holds 16 there, so a key adds its value to the score.
        for (size_t i = 0; i < a.size(); ++i) a[i] = c.trend != FLAT && i%D == 0 ? 16 : normal(rng)*c.sharp*c.qsize;
        for (int r = 0; r < c.keys; ++r) for (int g = 0; g < c.kvheads; ++g) for (int d = 0; d < D; ++d) {
            const float x = float(r)/c.keys;
            const float add = c.trend == RISE ? 200*x : c.trend == SLOW ? (r > 200 ? 7.5f : 0) : c.trend == FALL ? -200*x : c.trend == SPIKES ? (r%997 == 996 ? 20*(1 + r/997) : 0) : 0;
            K[at(r, g) + d] = half(d == 0 && c.trend != FLAT ? add : normal(rng));
            V[at(r, g) + d] = half(normal(rng));
        }
        std::vector<ggml_fp16_t> h(K.size());
        ggml_backend_tensor_set(q, a.data(), 0, ggml_nbytes(q));
        ggml_fp32_to_fp16_row(K.data(), h.data(), h.size()); ggml_backend_tensor_set(k, h.data(), 0, ggml_nbytes(k));
        ggml_fp32_to_fp16_row(V.data(), h.data(), h.size()); ggml_backend_tensor_set(v, h.data(), 0, ggml_nbytes(v));
        std::vector<float> mask(ggml_nelements(m), -INFINITY);
        std::vector<int> ids(c.keys);
        for (int i = 0; i < c.keys; ++i) ids[i] = i;
        const int keep = std::min(c.keep, c.keys);
        for (int n = 0; n < c.queries; ++n) {
            if (!c.block) for (int i = 0; i < keep; ++i) std::swap(ids[i], ids[i + rng()%(c.keys - i)]);
            for (int i = 0; i < keep; ++i) mask[size_t(n)*c.keys + ids[i]] = half(c.bias ? -c.bias*float(rng()%1000)/1000 : 0);
        }
        std::vector<ggml_fp16_t> hm(mask.size());
        ggml_fp32_to_fp16_row(mask.data(), hm.data(), hm.size()); ggml_backend_tensor_set(m, hm.data(), 0, ggml_nbytes(m));
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) { printf("%-22s FAILED\n", c.name); return 1; }
        std::vector<float> out(ggml_nelements(y));
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        size_t odd = 0;
        for (float f : out) odd += !std::isfinite(f);
        double err = 0, sum = 0, worst = 0;
        for (int s = 0; s < 96; ++s) { // sampled rows, all windows positions and heads
            const int n = odd_counts && s%2 ? c.queries - 1 - s/2%4 : (s*37 + s%4)%c.queries, hd = (s*5)%heads, g = hd/c.group;
            const float * Q = &a[(size_t(n)*heads + hd)*D];
            std::vector<double> w(c.keys), t(D, 0);
            double top = -1e300, total = 0, e = 0, z = 0;
            for (int pass = 0; pass < 2; ++pass) for (int r = 0; r < c.keys; ++r) {
                const float b = mask[size_t(n)*c.keys + r];
                if (b < -1e30f) continue;
                if (!pass) { w[r] = b; for (int d = 0; d < D; ++d) w[r] += double(half(Q[d]/16))*K[at(r, g) + d]; top = std::max(top, w[r]); }
                else { const double p = std::exp(w[r] - top); total += p; for (int d = 0; d < D; ++d) t[d] += p*V[at(r, g) + d]; }
            }
            for (int d = 0; d < D; ++d) { const double x = t[d]/total; e += std::pow(out[(size_t(n)*heads + hd)*D + d] - x, 2); z += x*x; }
            err += e; sum += z; worst = std::max(worst, rel(e, z));
        }
        printf("%-22s error %.6f  worst row %.6f  not finite %zu of %zu\n", c.name, rel(err, sum), worst, odd, out.size());
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return 0;
}

static int int8(ggml_backend_t gpu) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    struct I { const char * name; ggml_type type; int K, M, N; float spike; float wspike; int copies = 1; bool nan = false; };
    const I cases[] = {{"Q5_K plain", GGML_TYPE_Q5_K, 2048, 4096, 1024, 1, 1}, {"Q5_K channel x100", GGML_TYPE_Q5_K, 2048, 4096, 1024, 100, 1}, {"Q5_K channel x1000", GGML_TYPE_Q5_K, 2048, 4096, 1024, 1000, 1},
        {"Q8_0 plain", GGML_TYPE_Q8_0, 4096, 2048, 2048, 1, 1}, {"Q8_0 channel x1000", GGML_TYPE_Q8_0, 4096, 2048, 1024, 1000, 1}, {"Q8_0 weight x100", GGML_TYPE_Q8_0, 4096, 2048, 1024, 1, 100},
        {"Q8_0 one NaN input", GGML_TYPE_Q8_0, 4096, 2048, 1024, 1, 1, 1, true}, {"Q5_K 1023 tokens", GGML_TYPE_Q5_K, 2048, 4096, 1023, 1000, 1},
        {"Q5_K memory, 16 weights", GGML_TYPE_Q5_K, 4096, 4096, 1024, 1, 1, 16}, {"Q8_0 memory, 16 weights", GGML_TYPE_Q8_0, 4096, 4096, 1024, 1, 1, 16}};
    for (const auto & c : cases) @autoreleasepool {
        std::mt19937 rng(3);
        std::normal_distribution<float> normal;
        auto * ctx = ggml_init({1 << 20, nullptr, true}), * work = ggml_init({1 << 22, nullptr, true});
        std::vector<ggml_tensor *> w;
        for (int i = 0; i < c.copies; ++i) w.push_back(ggml_new_tensor_2d(ctx, c.type, c.K, c.M));
        auto * x = ggml_new_tensor_2d(work, GGML_TYPE_F32, c.K, c.N);
        ggml_tensor * y = nullptr, * all = nullptr;
        for (auto * t : w) { auto * z = ggml_mul_mat(work, t, x); if (!y) y = z; all = all ? ggml_add(work, all, z) : z; }
        auto * weights = ggml_backend_alloc_ctx_tensors(ctx, gpu), * temps = ggml_backend_alloc_ctx_tensors(work, gpu);
        if (!weights || !temps) return 1;
        ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<char> data(ggml_nbytes(w[0]));
        std::vector<float> plain(size_t(c.K)*c.M), in(size_t(c.K)*c.N), out(size_t(c.M)*c.N);
        auto fill = [&] {
            for (size_t i = 0; i < plain.size(); ++i) plain[i] = normal(rng)*(i%c.K == 300 ? c.wspike : 1);
            ggml_quantize_chunk(c.type, plain.data(), data.data(), 0, c.M, c.K, nullptr);
            for (int r = 0; r < c.M; ++r) ggml_get_type_traits(c.type)->to_float(data.data() + r*ggml_row_size(c.type, c.K), &plain[size_t(r)*c.K], c.K);
            for (auto * t : w) ggml_backend_tensor_set(t, data.data(), 0, data.size());
        };
        fill();
        for (size_t i = 0; i < in.size(); ++i) in[i] = normal(rng)*(i%c.K == 777 ? c.spike : 1);
        if (c.nan) in[5*size_t(c.K) + 9] = NAN;
        ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
        auto * graph = ggml_new_graph(work);
        ggml_build_forward_expand(graph, all);
        auto run = [&] {
            if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) { printf("FAILED\n"); exit(1); }
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            double e = 0, z = 0;
            for (int n = 0; n < c.N; n += c.N/7) for (int r = 0; r < c.M; r += 3) {
                double t = 0;
                for (int k = 0; k < c.K; ++k) t += double(plain[size_t(r)*c.K + k])*in[size_t(n)*c.K + k];
                e += std::pow(out[size_t(n)*c.M + r] - t, 2); z += t*t;
            }
            return rel(e, z);
        };
        const size_t before = dev.currentAllocatedSize;
        const double first = run();
        const size_t after = dev.currentAllocatedSize;
        int bad = 0;
        for (int r = 0; r < c.M; ++r) bad += !std::isfinite(out[5*size_t(c.M) + r]);
        fill();
        const double second = run();
        printf("%-24s error %.5f  after the weights change %.5f  extra memory %.1f MB for %.1f MB of weights  token 5 not finite %d of %d\n", c.name, first, second,
               (double(after) - before)/1e6, c.copies*data.size()/1e6, bad, c.M);
        fflush(stdout);
        ggml_backend_buffer_free(temps); ggml_backend_buffer_free(weights);
        ggml_free(ctx); ggml_free(work);
    }
    return 0;
}
int main(int argc, char ** argv) {
    auto * gpu = ggml_backend_metal_init();
    if (argc != 2 || !gpu) return 2;
    return strcmp(argv[1], "int8") ? attention(gpu, !strcmp(argv[1], "uneven")) : int8(gpu);
}
