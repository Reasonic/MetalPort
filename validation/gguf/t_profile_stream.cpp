// The whole stream mix (residual update, norm, Q8_0 projection, Q6_K gate, mean) on synthetic values, every output
// against the reference build. t_profile_stream save|compare FILE [CAPTURE]
// Pass 2 replaces the weights in place. "small buffer" leaves no room for copies. CAPTURE holds real values (t_profile_capture).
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
#include <string>
#include <vector>
struct Case { std::string name; int T; float big, size; bool zero; int runs; };
struct Real { std::string name; float scale[2]; std::vector<char> part[4]; };
int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    const bool save = !strcmp(argv[1], "save");
    FILE * file = fopen(argv[2], save ? "wb" : "rb");
    auto * gpu = ggml_backend_metal_init();
    if (!file || !gpu) return 1;
    const int D = 2048, S = 4, LO = 256, OUT = LO + S;
    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    struct Weights { ggml_context * ctx; ggml_backend_buffer_t buf; ggml_tensor * down, * up, * gamma; };
    // Weights in a buffer marked as weights, as a model has them. The spare tensor makes room for rounded copies.
    auto weights = [&](bool roomy) {
        Weights w;
        w.ctx = ggml_init({1 << 20, nullptr, true});
        w.down = ggml_new_tensor_2d(w.ctx, GGML_TYPE_Q8_0, D*S, OUT); w.up = ggml_new_tensor_2d(w.ctx, GGML_TYPE_Q6_K, LO, D*S);
        w.gamma = ggml_new_tensor_2d(w.ctx, GGML_TYPE_F32, D, S);
        if (roomy) ggml_new_tensor_1d(w.ctx, GGML_TYPE_F32, 32 << 20);
        w.buf = ggml_backend_alloc_ctx_tensors(w.ctx, gpu);
        ggml_backend_buffer_set_usage(w.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        return w;
    };
    auto fill = [&](ggml_tensor * t, float sd, float mean = 0) {
        std::vector<float> x(ggml_nelements(t));
        for (auto & f : x) f = mean + sd*normal(rng);
        std::vector<char> q(ggml_nbytes(t));
        if (t->type == GGML_TYPE_F32) memcpy(q.data(), x.data(), q.size());
        else ggml_quantize_chunk(t->type, x.data(), q.data(), 0, t->ne[1], t->ne[0], nullptr);
        ggml_backend_tensor_set(t, q.data(), 0, q.size());
    };
    auto fresh = [&](const Weights & w) { fill(w.down, 0.02f); fill(w.up, 0.05f); fill(w.gamma, 0.2f, 1); };
    auto run = [&](const Case & c, const Weights & w, const Real * real) {
        auto * down = w.down, * up = w.up, * gamma = w.gamma;
        auto * ctx = ggml_init({1 << 20, nullptr, true});
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, c.T), * skip = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, S, c.T), * z = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, c.T);
        auto * post = ggml_dsv4_hc_post(ctx, x, skip, z, nullptr);
        auto * xn = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, post, 1e-6f), gamma), D*S, c.T);
        auto * raw = ggml_mul_mat(ctx, down, xn);
        auto * scaled = ggml_scale(ctx, raw, real ? real->scale[0] : 0.25f);
        auto * lo = ggml_silu(ctx, ggml_view_2d(ctx, scaled, LO, c.T, scaled->nb[1], 0));
        auto * gate = ggml_mul_mat(ctx, up, lo);
        auto * mix = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, D, S, c.T), ggml_reshape_3d(ctx, gate, D, S, c.T), real ? real->scale[1] : 0.25f);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) return false;
        std::vector<float> a(ggml_nelements(skip));
        for (size_t i = 0; i < a.size(); ++i) a[i] = c.size*normal(rng);
        if (c.big != 1) for (int r = 0; r < c.T*S; ++r) a[size_t(r)*D + 77] = c.big*c.size;
        if (c.zero) for (int r = 0; r < c.T*S; r += 3) std::fill_n(&a[size_t(r)*D], D, 0.f);
        if (real) memcpy(a.data(), real->part[0].data(), real->part[0].size());
        ggml_backend_tensor_set(skip, a.data(), 0, ggml_nbytes(skip));
        std::vector<float> b(ggml_nelements(x)), share(ggml_nelements(z));
        for (auto & f : b) f = c.zero || real ? 0 : c.size*normal(rng);
        for (auto & f : share) f = 2/(1 + std::exp(-normal(rng)));
        ggml_backend_tensor_set(x, b.data(), 0, ggml_nbytes(x)); ggml_backend_tensor_set(z, share.data(), 0, ggml_nbytes(z));
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, mix);
        double best = 1e9;
        for (int i = 0; i < c.runs; ++i) {
            const auto t = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return false;
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        }
        printf("%-24s %7.3f ms", c.name.c_str(), best);
        if (real) { // largest value over RMS of each normalized row
            const auto * g = (const float *) real->part[1].data();
            std::vector<double> peak;
            for (int r = 0; r < c.T*S; ++r) { double top = 0, all = 0; for (int i = 0; i < D; ++i) { const double v = double(a[size_t(r)*D + i])*g[r%S*D + i]; top = std::max(top, std::abs(v)); all += v*v; } peak.push_back(top/std::sqrt(all/D + 1e-300)); }
            std::sort(peak.begin(), peak.end());
            printf(" | peak/RMS median %.1f 99%% %.1f max %.1f", peak[peak.size()/2], peak[peak.size()*99/100], peak.back());
        }
        ggml_tensor * outs[] = {post, raw, mix};
        const char * names[] = {"update", "projection", "mix"};
        for (int k = 0; k < 3; ++k) {
            std::vector<float> got(ggml_nelements(outs[k])), ref(got.size());
            ggml_backend_tensor_get(outs[k], got.data(), 0, ggml_nbytes(outs[k]));
            if (save) { fwrite(got.data(), 4, got.size(), file); continue; }
            if (fread(ref.data(), 4, ref.size(), file) != ref.size()) return false;
            const size_t n = outs[k]->ne[0];
            double e = 0, s = 0, worst = 0, slope = 0; size_t odd = 0, bad = 0;
            for (size_t r = 0; r < got.size()/n; ++r) {
                double er = 0, sr = 0;
                for (size_t i = r*n; i < (r + 1)*n; ++i) { odd += !std::isfinite(got[i]); const double d = double(got[i]) - ref[i]; er += d*d; sr += double(ref[i])*ref[i]; slope += double(got[i])*ref[i]; }
                e += er; s += sr;
                const double rel = sr > 0 ? std::sqrt(er/sr) : er > 0; worst = std::max(worst, rel); bad += !(rel < 0.1);
            }
            printf(" | %s error %.2e worst row %.2e slope %+.1e over 10%% %zu not finite %zu%s", names[k], std::sqrt(e/std::max(s, 1e-300)), worst, slope/s - 1, bad, odd, !memcmp(got.data(), ref.data(), got.size()*4) ? " identical" : "");
        }
        printf("\n"); fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };
    const Case cases[] = { {"4096 tokens", 4096, 1, 1, false, 8}, {"4092", 4092, 1, 1, false, 8}, {"2049", 2049, 1, 1, false, 2}, {"1027", 1027, 1, 1, false, 2},
        {"1024, one value 40x", 1024, 40, 1, false, 2}, {"2047, one value 400x", 2047, 400, 1, false, 2}, {"1500 tiny", 1500, 1, 1e-4f, false, 2}, {"1500 huge", 1500, 1, 3e4f, false, 2},
        {"1100 zero streams", 1100, 1, 1, true, 2}, {"1023 falls back", 1023, 1, 1, false, 2} };
    bool good = true;
    if (argc > 3) {
        FILE * in = fopen(argv[3], "rb");
        char name[64];
        while (in && good && fread(name, 1, 64, in) == 64) {
            Real x; size_t sizes[4];
            x.name = name;
            good = fread(x.scale, 4, 2, in) == 2 && fread(sizes, 8, 4, in) == 4;
            for (int i = 0; good && i < 4; ++i) { x.part[i].resize(sizes[i]); good = fread(x.part[i].data(), 1, sizes[i], in) == sizes[i]; }
            auto w = weights(true);
            ggml_tensor * to[] = {w.gamma, w.down, w.up};
            for (int i = 0; good && i < 3; ++i) { good = ggml_nbytes(to[i]) == sizes[i + 1]; if (good) ggml_backend_tensor_set(to[i], x.part[i + 1].data(), 0, sizes[i + 1]); }
            good = good && run({x.name, 1024, 1, 1, false, 2}, w, &x);
            ggml_backend_buffer_free(w.buf); ggml_free(w.ctx);
        }
        good = good && in;
    } else {
        auto w = weights(true), tight = weights(false);
        fresh(w); fresh(tight);
        for (const auto & c : cases) good = good && run(c, w, nullptr);
        fresh(w);
        good = good && run({"4096, new weights", 4096, 1, 1, false, 2}, w, nullptr) && run({"1500, small buffer", 1500, 1, 1, false, 2}, tight, nullptr);
        for (auto & x : {w, tight}) { ggml_backend_buffer_free(x.buf); ggml_free(x.ctx); }
    }
    fclose(file);
    ggml_backend_free(gpu);
    if (!good) printf("FAILED\n");
    return !good;
}
