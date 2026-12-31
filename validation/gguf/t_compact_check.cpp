// Products with weights in the compact order of build_t_compact against the same weights in the usual order, through the whole Metal backend.
// Covers every kernel for the order, products without one (they read a copy), a view, a matrix that does not fit, and reading weights back.
// Needs a fast build and MP_M2_UNIT=1. usage: t_compact_check [COLUMNS ROWS]      Uses the GPU for a few seconds.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    const auto type = reinterpret_cast<ggml_backend_buffer_type_t (*)()>(dlsym(RTLD_DEFAULT, "mp_compact_type"));
    if (!gpu || !type || !type()) { std::puts("no compact order here"); return 2; }
    const int64_t K = argc > 2 ? atoi(argv[1]) : 6656, M = argc > 2 ? atoi(argv[2]) : 1024;
    std::mt19937 rng(5);
    std::vector<uint8_t> even(K/256*M*144), odd;
    for (size_t i = 0; i < even.size(); i += 144) {
        const __fp16 s[2] = {__fp16(0.002f + (rng() % 1000)*1e-5f), __fp16(0.0005f + (rng() % 1000)*1e-6f)};
        std::memcpy(&even[i], s, 4);
        const int low = 1 + rng() % 32;
        for (int j = 0; j < 4; ++j) { even[i + 4 + j] = 1; even[i + 8 + j] = (low & 63) | (low >> 4) << 6; even[i + 12 + j] = 1 | (low & 15) << 4; }
        for (int j = 16; j < 144; ++j) even[i + j] = rng();
    }
    odd = even;
    for (size_t i = 0; i < odd.size(); i += 144) { const __fp16 s = 0.002f + (rng() % 1000)*1e-5f; std::memcpy(&odd[i], &s, 2); }
    odd[144*77 + 5] = 3;                    // one group with another scale
    std::normal_distribution<float> normal;
    int bad = 0;
    for (const bool fits : {true, false}) {
        const auto & data = fits ? even : odd;
        ggml_context * wc = ggml_init({ggml_tensor_overhead()*8, nullptr, true}), * wp = ggml_init({ggml_tensor_overhead()*8, nullptr, true});
        ggml_tensor * small = ggml_new_tensor_2d(wc, GGML_TYPE_Q4_K, K, M), * last = ggml_new_tensor_2d(wc, GGML_TYPE_Q4_K, K, M), * plain = ggml_new_tensor_2d(wp, GGML_TYPE_Q4_K, K, M);
        ggml_backend_buffer_t bc = ggml_backend_alloc_ctx_tensors_from_buft(wc, type()), bp = ggml_backend_alloc_ctx_tensors(wp, gpu);
        for (auto b : {bc, bp}) ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto * t : {small, last, plain}) ggml_backend_tensor_set(t, data.data(), 0, data.size());
        std::printf("%s: %.1f of %.1f MB\n", fits ? "one scale" : "several scales", ggml_backend_buffer_get_size(bc)/2e6, ggml_backend_buffer_get_size(bp)/1e6);
        const auto run = [&](const char * name, ggml_tensor * w, ggml_type xt, int rows, const std::vector<float> & x, const std::function<ggml_tensor *(ggml_context *, ggml_tensor *, ggml_tensor *)> & make) {
            ggml_context * c = ggml_init({ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true});
            ggml_tensor * in = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, rows);
            ggml_tensor * out = make(c, w, xt == GGML_TYPE_F32 ? in : ggml_cast(c, in, xt));
            ggml_cgraph * g = ggml_new_graph(c);
            ggml_build_forward_expand(g, out);
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, gpu);
            ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
            std::vector<float> res(ggml_nelements(out));
            if (ggml_backend_graph_compute(gpu, g) != GGML_STATUS_SUCCESS) { std::printf("%s failed\n", name); std::exit(1); }
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_backend_buffer_free(b); ggml_free(c);
            return res;
        };
        const auto product = [](ggml_context * c, ggml_tensor * w, ggml_tensor * x) { return ggml_mul_mat(c, w, x); };
        const auto part = [&](ggml_context * c, ggml_tensor * w, ggml_tensor * x) { return ggml_mul_mat(c, ggml_view_2d(c, w, K, M/2, w->nb[1], w->nb[1]*(M/4)), x); };
        struct test { const char * name; int rows; ggml_type type; bool view; };
        std::vector<test> tests;
        for (int n : {1, 2, 3, 4, 7, 8, 9, 12, 16, 17, 40, 100, 383, 384, 500, 700}) tests.push_back({"product", n, GGML_TYPE_F32, false});
        tests.push_back({"FP16 inputs", 40, GGML_TYPE_F16, false});
        tests.push_back({"view", 8, GGML_TYPE_F32, true});
        for (const auto & t : tests) {
            std::vector<float> x(K*t.rows);
            for (auto & v : x) v = normal(rng);
            const auto want = run(t.name, plain, t.type, t.rows, x, t.view ? std::function<ggml_tensor *(ggml_context *, ggml_tensor *, ggml_tensor *)>(part) : product);
            for (auto * w : {small, last}) {
                const auto got = run(t.name, w, t.type, t.rows, x, t.view ? std::function<ggml_tensor *(ggml_context *, ggml_tensor *, ggml_tensor *)>(part) : product);
                double diff = 0, sum = 0;
                for (size_t i = 0; i < want.size(); ++i) { diff += std::pow(double(got[i]) - want[i], 2); sum += std::pow(double(want[i]), 2); }
                const double error = std::sqrt(diff/sum);
                const bool good = error < 2e-3;
                bad += !good;
                if (!good || w == small) std::printf("  %-12s %4d rows: error %.1e%s\n", t.name, t.rows, error, good ? "" : "  WRONG");
            }
        }
        std::vector<uint8_t> back(data.size());
        ggml_backend_tensor_get(last, back.data(), 0, back.size());
        size_t codes = 0;
        for (size_t i = 0; i < back.size(); i += 144) codes += std::memcmp(&back[i + 16], &data[i + 16], 128) != 0;
        bad += codes != 0 || (!fits && back != data);
        std::printf("  read back: %zu blocks with other codes%s\n", codes, !fits ? back == data ? ", all bytes equal" : ", bytes differ  WRONG" : "");
        ggml_backend_buffer_free(bc); ggml_backend_buffer_free(bp); ggml_free(wc); ggml_free(wp);
    }
    ggml_backend_free(gpu);
    std::puts(bad ? "FAILED" : "passed");
    return bad != 0;
}
