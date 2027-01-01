// Our engine's long Muse prompts against the values of stock llama.cpp, and their time.
// t_muse_long MODEL KERNELS DUMP [time|trace]     DUMP comes from muse_dump.cpp: the tokens, and of 16 rows the stream after every layer and the scores
// LONG_MODELS: folder of Core ML models, without it the GPU works alone. LONG_ROWS=up,down: rows of the processor. LONG_LATE: see long.h
//   without a word: the largest and the mean error of each layer's stream, relative to the length of a row, and the scores' errors. Fails above the limit
#include "../../../metalport/gguf/core/muse/long.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 4) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string what = argc > 4 ? argv[4] : "values";
    FILE * f = fopen(argv[3], "rb");
    int head[3] = {};       // tokens, layers, rows
    if (!f || fread(head, 4, 3, f) != 3) { printf("no dump\n"); return 1; }
    const int n = head[0], layers = head[1], rows = head[2];
    const auto want = [&](auto & v) { if (fread(v.data(), sizeof v[0], v.size(), f) != v.size()) { printf("the dump is too short\n"); exit(1); } };
    std::vector<int32_t> ids(size_t(n), 0), at(size_t(rows), 0);
    std::vector<float> stream(size_t(layers)*size_t(rows)*muse::WIDTH), scores(size_t(rows)*muse::TOKENS);
    want(ids); want(at); want(stream); want(scores);
    fclose(f);
    core::Engine engine({argv[2], std::string(argv[2]) + "/muse"});
    engine.rows = 1;
    muse::Split split;
    const char * models = getenv("LONG_MODELS"), * parts = getenv("LONG_ROWS"), * late = getenv("LONG_LATE");
    if (models) split.models = models; else split.up = split.down = 0;
    if (parts && sscanf(parts, "%d,%d", &split.up, &split.down) != 2) return 2;
    if (late) split.late = atoi(late);
    muse::Long model(engine, argv[1], layers, n, split);
    const auto units = [&] { printf("     GPU %.0f ms, Neural Engine %.0f ms in %d products, processor %.0f ms\n", model.chip*1e3, model.neural_time*1e3, model.neural_products, model.cores_time*1e3); };
    int last = 0;           // rows at the end of the prompt that the dump has
    while (last < rows && at[size_t(rows - 1 - last)] == n - 1 - last) ++last;
    bool good = true;
    if (what == "values") {
        std::vector<double> worst(size_t(layers), 0), sum(size_t(layers), 0);
        model.watch = [&](int layer, int, const float * x, int first, int count) {
            for (size_t r = 0; r < size_t(rows); ++r) {
                const int t = at[r] - first;
                if (t < 0 || t >= count) continue;
                const float * a = x + size_t(t)*muse::WIDTH, * b = stream.data() + (size_t(layer)*size_t(rows) + r)*muse::WIDTH;
                double off = 0, all = 0;
                for (int d = 0; d < muse::WIDTH; ++d) { off += std::pow(double(a[d]) - b[d], 2); all += double(b[d])*b[d]; }
                const double e = std::sqrt(off/all);
                worst[size_t(layer)] = std::max(worst[size_t(layer)], e); sum[size_t(layer)] += e;
                if (!(e < 1e9)) worst[size_t(layer)] = 1e9;
            }
            if (first + count == n) printf("layer %2d: mean error %.2e, largest %.2e\n", layer, sum[size_t(layer)]/rows, worst[size_t(layer)]);
        };
        const float * got = model.read(ids.data(), n, last);
        for (int r = 0; r < last; ++r) {
            const float * a = got + size_t(r)*muse::TOKENS, * b = scores.data() + size_t(rows - last + r)*muse::TOKENS;
            double za = 0, zb = 0, kl = 0, far = 0;
            const float ma = *std::max_element(a, a + muse::TOKENS), mb = *std::max_element(b, b + muse::TOKENS);
            for (int i = 0; i < muse::TOKENS; ++i) { za += std::exp(double(a[i]) - ma); zb += std::exp(double(b[i]) - mb); far = std::max(far, std::abs(double(a[i]) - b[i])); }
            for (int i = 0; i < muse::TOKENS; ++i) { const double pb = std::exp(double(b[i]) - mb)/zb; if (pb > 0) kl += pb*((double(b[i]) - mb - std::log(zb)) - (double(a[i]) - ma - std::log(za))); }
            const bool same = std::max_element(a, a + muse::TOKENS) - a == std::max_element(b, b + muse::TOKENS) - b;
            printf("token %d: largest error of a score %.3f, KL %.2e, %s best token\n", n - last + r, far, kl, same ? "same" : "OTHER");
            good = good && kl < 0.02;
        }
        units();
        good = good && *std::max_element(worst.begin(), worst.end()) < 0.1;
        printf(good ? "passed\n" : "FAILED\n");
    } else {
        model.trace = what == "trace";
        for (int i = 0; i < 4; ++i) {
            model.read(ids.data(), n, 1);
            printf("%s %d tokens: %.0f ms, %.0f tokens/s\n", i ? "  " : "first", n, model.total*1e3, n/model.total);
            units();
            if (model.trace && i == 1) break;
        }
        std::vector<std::pair<double, std::string>> by;
        for (const auto & [name, t] : model.steps) by.push_back({t.first, name});
        std::sort(by.rbegin(), by.rend());
        for (const auto & [t, name] : by) printf("  %-22s %8.1f ms in %d steps\n", name.c_str(), t*1e3, model.steps[name].second);
    }
    return good ? 0 : 1;
} }
