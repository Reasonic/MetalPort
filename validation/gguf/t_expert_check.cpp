// Compare joint expert blocks (gate, up, SwiGLU, down) between two Metal builds.
// check save FILE | check compare FILE.  Each case runs, then the weights are replaced and it runs again.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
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
    struct Case { const char * name; int k, m, out, n, experts, top; bool spike; float gain; };
    const Case cases[] = {
        {"model shape", 2048, 512, 2048, 2048, 256, 8, false, 1}, {"one large channel", 2048, 512, 2048, 2048, 256, 8, true, 1},
        {"odd token count", 2048, 512, 2048, 733, 256, 8, false, 1}, {"smallest batch", 2048, 512, 2048, 256, 64, 8, false, 1},
        {"four tokens", 2048, 512, 2048, 4, 256, 8, false, 1}, {"255 tokens", 2048, 512, 2048, 255, 64, 8, false, 1},
        {"small weights", 2048, 512, 2048, 512, 32, 4, false, 1e-3f}, {"other widths", 1024, 768, 1024, 600, 60, 6, false, 1},
        {"width not a multiple of 128", 1024, 512, 1088, 600, 32, 4, false, 1},
    };
    for (const auto & c : cases) for (int sum_ = 0; sum_ < 2; ++sum_) {
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        auto * mix = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, c.top, c.n);
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, 1, c.n);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.top, c.n);
        auto * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ4_XS, c.k, c.m, c.experts), * up = ggml_dup_tensor(ctx, gate);
        auto * down = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, c.m, c.out, c.experts);
        auto * wb = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!wb) return 1;
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto * cg = ggml_init({1 << 20, nullptr, true});
        auto * glu = ggml_swiglu_split(cg, ggml_mul_mat_id(cg, gate, x, ids), ggml_mul_mat_id(cg, up, x, ids));
        auto * y = ggml_mul_mat_id(cg, down, glu, ids);
        if (sum_) {   // weighted sum over the experts, as the model builds it
            auto * all = ggml_mul(cg, y, mix);
            std::vector<ggml_tensor *> parts;
            for (int i = 0; i < c.top; ++i) parts.push_back(ggml_view_2d(cg, all, c.out, c.n, all->nb[2], i*all->nb[1]));
            y = parts[0];
            for (int i = 1; i < c.top; ++i) y = ggml_add(cg, y, parts[i]);
        }
        auto * graph = ggml_new_graph(cg);
        if (sum_) for (auto * t = y; t->op == GGML_OP_ADD; t = t->src[0]) if (t->src[0]->op == GGML_OP_VIEW) {
            std::vector<ggml_tensor *> order = {t->src[0]};
            for (auto * u = y; u->op == GGML_OP_ADD; u = u->src[0]) order.insert(order.begin() + 1, u->src[1]);
            for (auto * v : order) ggml_build_forward_expand(graph, v);
        }
        ggml_build_forward_expand(graph, y);
        auto * alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        if (!ggml_gallocr_alloc_graph(alloc, graph)) return 1;
        std::mt19937 rng(5);
        std::normal_distribution<float> normal;
        std::vector<int32_t> route(ggml_nelements(ids));
        for (int n = 0; n < c.n; ++n) for (int i = 0, base = rng()%7 ? rng()%16 : rng()%c.experts; i < c.top; ++i) route[n*c.top + i] = (base + i*(c.experts/c.top - 1))%c.experts;
        std::vector<float> in(size_t(c.k)*c.n), out(ggml_nelements(y)), ref(out.size());
        for (float & f : in) f = normal(rng);
        if (c.spike) for (int n = 0; n < c.n; ++n) in[size_t(n)*c.k + 777] *= 40;
        std::vector<float> share(size_t(c.top)*c.n);
        for (float & f : share) f = (rng()%1000)*2e-4f;
        ggml_backend_tensor_set(mix, share.data(), 0, ggml_nbytes(mix));
        ggml_backend_tensor_set(ids, route.data(), 0, ggml_nbytes(ids));
        ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<char> cpu[3];
            for (auto * t : {gate, up, down}) {
                const int width = t->ne[0], rows = 192;
                std::vector<float> v(size_t(rows)*width);
                std::vector<char> q(rows*ggml_row_size(t->type, width));
                for (int r = 0; r < rows; ++r) { const float s = c.gain*(pass ? 0.4f : 0.05f)*(0.5f + (rng()%100)*0.01f); for (int i = 0; i < width; ++i) v[size_t(r)*width + i] = normal(rng)*s; }
                ggml_quantize_chunk(t->type, v.data(), q.data(), 0, rows, width, nullptr);
                cpu[t == gate ? 0 : t == up ? 1 : 2] = q;
                for (size_t pos = 0; pos < ggml_nbytes(t); pos += q.size()) ggml_backend_tensor_set(t, q.data(), pos, std::min(q.size(), ggml_nbytes(t) - pos));
            }
            if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return 1;
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            // The first rows again in FP64 on the CPU, from the unpacked weights.
            if (!sum_) {
                double err = 0, sum = 0;
                std::vector<float> wg(c.k), wu(c.k), wd(c.m);
                auto unpack = [&](ggml_tensor * t, int e, int r, std::vector<float> & v) {
                    const size_t bytes = ggml_row_size(t->type, t->ne[0]);
                    ggml_get_type_traits(t->type)->to_float(cpu[t == gate ? 0 : t == up ? 1 : 2].data() + (size_t(e)*t->ne[1] + r)*bytes%cpu[t == gate ? 0 : t == up ? 1 : 2].size(), v.data(), t->ne[0]);
                };
                for (int i = 0; i < c.top; ++i) {
                    const int e = route[i];
                    std::vector<double> h(c.m);
                    for (int r = 0; r < c.m; ++r) {
                        unpack(gate, e, r, wg); unpack(up, e, r, wu);
                        double g = 0, u = 0;
                        for (int k = 0; k < c.k; ++k) { g += double(wg[k])*in[k]; u += double(wu[k])*in[k]; }
                        h[r] = g/(1 + std::exp(-g))*u;
                    }
                    for (int r = 0; r < c.out; ++r) {
                        unpack(down, e, r, wd);
                        double v = 0;
                        for (int k = 0; k < c.m; ++k) v += double(wd[k])*h[k];
                        const double d = out[size_t(i)*c.out + r] - v;
                        err += d*d; sum += v*v;
                    }
                }
                printf("%-28s against FP64, weights %d: relative error %.6f\n", c.name, pass + 1, std::sqrt(err/sum));
            }
            if (save) { fwrite(out.data(), 4, out.size(), file); continue; }
            if (fread(ref.data(), 4, ref.size(), file) != ref.size()) return 1;
            double err = 0, sum = 0, worst = 0; size_t bad = 0, same = 0;
            for (size_t r = 0; r < out.size(); r += c.out) {
                double e = 0, s = 0;
                for (int i = 0; i < c.out; ++i) { const double d = double(out[r+i]) - ref[r+i]; e += d*d; s += double(ref[r+i])*ref[r+i]; bad += !std::isfinite(out[r+i]); same += !memcmp(&out[r+i], &ref[r+i], 4); }
                err += e; sum += s; if (s > 0) worst = std::max(worst, std::sqrt(e/s));
            }
            printf("%-28s %s weights %d: relative error %.5f, worst row %.5f, identical %.1f%%, not finite %zu\n", c.name, sum_ ? "sum " : "rows", pass + 1, std::sqrt(err/sum), worst, 100.*same/out.size(), bad);
        }
        ggml_gallocr_free(alloc);
        ggml_free(cg);
        ggml_backend_buffer_free(wb);
        ggml_free(ctx);
    }
    // Dense projections: alone in their buffer, then in a buffer large enough to allow a stored INT8 copy.
    for (int roomy = 0; roomy < 2; ++roomy) for (auto type : {GGML_TYPE_Q5_K, GGML_TYPE_Q8_0}) {
        const int k = 2048, m = 4096, n = 1500;
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        auto * w = ggml_new_tensor_2d(ctx, type, k, m), * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        if (roomy) ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 64 << 20);
        auto * wb = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!wb) return 1;
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto * cg = ggml_init({1 << 20, nullptr, true});
        auto * y = ggml_mul_mat(cg, w, x);
        auto * graph = ggml_new_graph(cg);
        ggml_build_forward_expand(graph, y);
        auto * alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        if (!ggml_gallocr_alloc_graph(alloc, graph)) return 1;
        std::mt19937 rng(9);
        std::normal_distribution<float> normal;
        std::vector<float> in(size_t(k)*n), v(size_t(k)*m), out(size_t(m)*n), ref(out.size());
        for (float & f : in) f = normal(rng);
        ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
        std::vector<char> q(ggml_nbytes(w));
        for (int pass = 0; pass < 3; ++pass) {
            if (pass < 2) {
                for (float & f : v) f = normal(rng);
                ggml_quantize_chunk(type, v.data(), q.data(), 0, m, k, nullptr);
                ggml_backend_tensor_set(w, q.data(), 0, q.size());
            }
            if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return 1;
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            if (save) { fwrite(out.data(), 4, out.size(), file); continue; }
            if (fread(ref.data(), 4, ref.size(), file) != ref.size()) return 1;
            double err = 0, sum = 0;
            for (size_t i = 0; i < out.size(); ++i) { const double d = double(out[i]) - ref[i]; err += d*d; sum += double(ref[i])*ref[i]; }
            printf("dense %s, %s buffer, pass %d%s: relative error %.5f\n", ggml_type_name(type), roomy ? "large" : "small", pass + 1, pass == 1 ? " (new weights)" : "", std::sqrt(err/sum));
        }
        ggml_gallocr_free(alloc);
        ggml_free(cg);
        ggml_backend_buffer_free(wb);
        ggml_free(ctx);
    }
    ggml_backend_free(gpu);
    fclose(file);
}
