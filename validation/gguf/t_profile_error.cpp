// CPU only: which rounding step makes the mix of real residual streams wrong? t_profile_error CAPTURE
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>
typedef std::vector<float> Vec;
// Round n values with one scale per part of `seg` values. bits 8 or, for two INT8 planes, 15.
static Vec rounded(const Vec & x, int seg, double levels = 127) {
    Vec y(x.size());
    for (size_t a = 0; a < x.size(); a += seg) {
        float top = 0;
        for (int i = 0; i < seg; ++i) top = std::max(top, std::abs(x[a + i]));
        const double s = top > 0 ? top/levels : 1;
        for (int i = 0; i < seg; ++i) y[a + i] = float(std::rint(x[a + i]/s)*s);
    }
    return y;
}
int main(int argc, char ** argv) {
    FILE * in = argc > 1 ? fopen(argv[1], "rb") : nullptr;
    if (!in) return 2;
    ggml_init_params p{1 << 20, nullptr, true}; ggml_free(ggml_init(p)); // fills the type tables
    const int D = 2048, S = 4, LO = 256, OUT = 260, N = 48;
    struct Way { const char * name; int streams, down_x, down_w, gate_x, gate_w; double fine; };
    // 0 = as in the model, else values per scale
    const std::vector<Way> ways = { {"projection inputs", 0, D, 0, 0, 0, 127}, {"projection weights", 0, 0, D*S, 0, 0, 127}, {"mix reads INT8 streams", D, 0, 0, 0, 0, 127},
        {"mix, scale per 128", 128, 0, 0, 0, 0, 127}, {"gate inputs", 0, 0, 0, LO, 0, 127}, {"gate inputs, 2 scales", 0, 0, 0, 128, 0, 127}, {"gate inputs, 4 scales", 0, 0, 0, 64, 0, 127},
        {"gate inputs, 8 scales", 0, 0, 0, 32, 0, 127}, {"gate weights", 0, 0, 0, 0, LO, 127}, {"gate weights, 2 scales", 0, 0, 0, 0, 128, 127}, {"gate inputs two planes", 0, 0, 0, LO, 0, 32000},
        {"stream8", D, D, D*S, 0, 0, 127}, {"stream8Gate", D, D, D*S, LO, LO, 127}, {"stream8 + weights INT8, inputs fine", D, D, D*S, LO, LO, 32000}, {"stream8Gate + 2 scales", D, D, D*S, 128, 128, 127} };
    std::map<std::string, std::vector<double>> all, logits;
    std::vector<double> peaks;
    char name[64];
    while (fread(name, 1, 64, in) == 64) {
        float scale[2]; size_t sizes[4];
        std::vector<char> part[4];
        if (fread(scale, 4, 2, in) != 2 || fread(sizes, 8, 4, in) != 4) return 1;
        for (int i = 0; i < 4; ++i) { part[i].resize(sizes[i]); if (fread(part[i].data(), 1, sizes[i], in) != sizes[i]) return 1; }
        Vec down(size_t(D)*S*OUT), up(size_t(LO)*D*S);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(part[2].data(), down.data(), down.size());
        ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(part[3].data(), up.data(), up.size());
        const auto * post = (const float *) part[0].data(), * gamma = (const float *) part[1].data();
        const Vec down8 = rounded(down, D*S), up8 = rounded(up, LO), up8b = rounded(up, 128);
        std::vector<std::vector<double>> err(ways.size(), std::vector<double>(4*N));
        std::vector<double> peak(N);
        std::vector<std::thread> pool;
        for (int w = 0; w < 12; ++w) pool.emplace_back([&, w] { for (int n = w; n < N; n += 12) {
            Vec x(D*S);
            for (int h = 0; h < S; ++h) {
                const float * from = post + (size_t(n)*21*S + h)*D;
                double sum = 0;
                for (int i = 0; i < D; ++i) sum += double(from[i])*from[i];
                for (int i = 0; i < D; ++i) x[h*D + i] = float(from[i]/std::sqrt(sum/D + 1e-6)*gamma[h*D + i]);
            }
            auto run = [&](const Way & way, Vec & g, Vec & mix, bool note) {
                const Vec xd = way.down_x ? rounded(x, way.down_x) : x, xm = way.streams ? rounded(x, way.streams) : x;
                const Vec & dw = way.down_w ? down8 : down, & uw = !way.gate_w ? up : way.gate_w == LO ? up8 : up8b;
                Vec lo(LO);
                for (int m = 0; m < LO; ++m) { double s = 0; for (int i = 0; i < D*S; ++i) s += double(xd[i])*dw[size_t(m)*D*S + i]; s *= scale[0]; lo[m] = float(s/(1 + std::exp(-s))); }
                if (note) { double top = 0, sq = 0; for (float f : lo) { top = std::max(top, std::abs(double(f))); sq += f*f; } peak[n] = top/std::sqrt(sq/LO); }
                if (way.gate_x) lo = rounded(lo, way.gate_x, way.fine);
                g.assign(D*S, 0); mix.assign(D, 0);
                for (int r = 0; r < D*S; ++r) { double s = 0; for (int i = 0; i < LO; ++i) s += double(lo[i])*uw[size_t(r)*LO + i]; g[r] = float(s); mix[r%D] += float(scale[1]*xm[r]/(1 + std::exp(-s))); }
            };
            Vec g0, m0, g, m;
            run({"", 0, 0, 0, 0, 0, 127}, g0, m0, true);
            for (size_t k = 0; k < ways.size(); ++k) {
                run(ways[k], g, m, false);
                for (int i = 0; i < D*S; ++i) err[k][4*n] += std::pow(double(g[i]) - g0[i], 2);
                for (int i = 0; i < D; ++i) { err[k][4*n + 1] += std::pow(double(m[i]) - m0[i], 2); err[k][4*n + 2] += double(m0[i])*m0[i]; }
            }
        } });
        for (auto & t : pool) t.join();
        for (size_t k = 0; k < ways.size(); ++k) {
            double g = 0, e = 0, s = 0;
            for (int n = 0; n < N; ++n) { g += err[k][4*n]; e += err[k][4*n + 1]; s += err[k][4*n + 2]; }
            all[ways[k].name].push_back(std::sqrt(e/s)); logits[ways[k].name].push_back(std::sqrt(g/N/(D*S)));
        }
        std::sort(peak.begin(), peak.end()); peaks.push_back(peak[N/2]);
    }
    printf("half layers %zu, gate inputs peak/RMS median %.1f to %.1f\n", peaks.size(), *std::min_element(peaks.begin(), peaks.end()), *std::max_element(peaks.begin(), peaks.end()));
    for (const auto & w : ways) {
        const auto & v = all[w.name], & g = logits[w.name];
        double a = 0, b = 0; for (double x : v) a += x/v.size(); for (double x : g) b += x/g.size();
        printf("%-38s mix error mean %.4f max %.4f | gate score off by %.4f RMS\n", w.name, a, *std::max_element(v.begin(), v.end()), b);
    }
}
