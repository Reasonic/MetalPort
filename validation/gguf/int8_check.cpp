// Check INT8 prompt projections against exact ones on the same inputs.
// int8_check save FILE    run and write outputs
// int8_check compare FILE run and print the relative error against FILE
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

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    const bool save = !strcmp(argv[1], "save");
    FILE * file = fopen(argv[2], save ? "wb" : "rb");
    auto * gpu = ggml_backend_metal_init();
    if (!file || !gpu) return 1;
    struct Case { ggml_type type; int k, m, n; bool spike; int experts = 0; };
    const Case cases[] = {
        {GGML_TYPE_Q5_K, 2048, 12288, 2048, false}, {GGML_TYPE_Q5_K, 2048, 12288, 2048, true},
        {GGML_TYPE_Q5_K, 2048, 1000, 1500, true},   {GGML_TYPE_Q8_0, 4096, 2048, 2048, false},
        {GGML_TYPE_Q8_0, 2048, 8192, 2048, true},   {GGML_TYPE_Q8_0, 8192, 260, 2044, false},
        {GGML_TYPE_Q8_0, 2048, 512, 2048, false},   {GGML_TYPE_Q8_0, 2048, 2100, 512, false},
        {GGML_TYPE_Q5_K, 2048, 2100, 1500, true},
        {GGML_TYPE_IQ4_XS, 2048, 512, 2048, false, 64}, {GGML_TYPE_IQ4_XS, 2048, 512, 700, true, 64},
    };
    for (const auto & c : cases) {
        std::mt19937 rng(11);
        std::normal_distribution<float> normal;
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        const int copies = std::max(c.experts, 1), top = 8;
        auto * w = ggml_new_tensor_3d(ctx, c.type, c.k, c.m, copies);
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, c.experts ? 1 : c.n, c.experts ? c.n : 1);
        // Experts run as the model does: gate, up, gated product, down.
        ggml_tensor * up = nullptr, * down = nullptr, * ids = nullptr, * y;
        if (c.experts) {
            up = ggml_dup_tensor(ctx, w);
            down = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, c.m, c.k, copies);
            ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top, c.n);
            y = ggml_mul_mat_id(ctx, w, x, ids);
            y = ggml_mul_mat_id(ctx, down, ggml_swiglu_split(ctx, y, ggml_mul_mat_id(ctx, up, x, ids)), ids);
        } else y = ggml_mul_mat(ctx, w, x);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) return 1;
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const int chunk = std::min(c.m, 256);
        std::vector<float> in(size_t(c.k)*c.n), out(ggml_nelements(y)), ref(out.size());
        for (auto * t : {w, up, down}) {
            if (!t) continue;
            const int width = t->ne[0];
            std::vector<float> v(size_t(chunk)*width);
            std::vector<char> q(chunk*ggml_row_size(t->type, width));
            for (float & f : v) f = normal(rng)*(c.experts ? 0.05f : 1.f);
            ggml_quantize_chunk(t->type, v.data(), q.data(), 0, chunk, width, nullptr);
            for (size_t pos = 0; pos < ggml_nbytes(t); pos += q.size())
                ggml_backend_tensor_set(t, q.data(), pos, std::min(q.size(), ggml_nbytes(t) - pos));
        }
        if (ids) {
            std::vector<int32_t> route(ggml_nelements(ids));
            // Distinct experts per token, with uneven popularity.
            for (int n = 0; n < c.n; ++n) for (int i = 0, base = rng()%7 ? rng()%16 : rng()%64; i < top; ++i) route[n*top + i] = (base + i*5)%64;
            ggml_backend_tensor_set(ids, route.data(), 0, ggml_nbytes(ids));
        }
        for (float & f : in) f = normal(rng);
        // A few channels far larger than the rest, as real hidden states can have.
        if (c.spike) for (int n = 0; n < c.n; ++n) in[size_t(n)*c.k + 777] *= 40;
        ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        double best = 1e9;
        for (int i = 0; i < 12; ++i) {
            const auto t = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return 1;
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        }
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        double err = 0, sum = 0, worst = 0;
        if (save) fwrite(out.data(), sizeof(float), out.size(), file);
        else {
            if (fread(ref.data(), sizeof(float), ref.size(), file) != ref.size()) return 1;
            for (size_t i = 0; i < out.size(); ++i) {
                const double d = double(out[i]) - ref[i];
                err += d*d; sum += double(ref[i])*ref[i]; worst = std::max(worst, std::abs(d));
            }
        }
        printf("%s %d %d %d spike=%d ms=%.3f relative=%.5f worst=%.3f rms=%.3f\n", ggml_type_name(c.type), c.k, c.m, c.n,
               c.spike, best, sum ? std::sqrt(err/sum) : 0., worst, std::sqrt(sum/out.size()));
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(gpu);
    fclose(file);
}
