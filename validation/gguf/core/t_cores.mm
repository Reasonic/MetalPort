// INT8 products on the processor's matrix unit against plain whole sums, with random bytes, for every number of tokens that a prompt's end may have. No Core ML, no GPU, no model. Fails at any difference.
// clang++ -std=c++20 -O2 -fobjc-arc -I metalport/gguf/core validation/gguf/core/t_cores.mm metalport/gguf/core/units.mm -framework Metal -framework Foundation -framework CoreML -framework CoreVideo -o t_cores
#include "units.h"
#include <algorithm>
#include <cstdio>
#include <random>
#include <time.h>
#include <vector>

static double now() { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW))*1e-6; }

int main() {
    if (!core::cores_ready()) { printf("no matrix unit here\n"); return 0; }
    std::mt19937 dice(7);
    bool good = true;
    for (const auto & [K, M] : {std::pair{6656, 3840}, std::pair{19968, 1536}, std::pair{6656, 32}, std::pair{6656, 160}}) {
        constexpr int most = 1024;
        const size_t k = size_t(K);
        std::vector<int8_t> x(most*k), w(size_t(M)*k), xs(x.size()), ws(w.size());
        for (auto * v : {&x, &w}) for (auto & b : *v) b = int8_t(int(dice() % 255) - 127);
        std::vector<__fp16> want(size_t(most)*size_t(M));
        core::plain_product(K, M, most, x.data(), w.data(), want.data());
        core::cores_pack(K, most, x.data(), xs.data());
        core::cores_pack(K, M, w.data(), ws.data());
        for (const int N : {16, 32, 48, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 1024}) {
            std::vector<__fp16> y(size_t(N + 16)*size_t(M), __fp16(-7));
            double best = 1e9;
            for (int i = 0; i < 9; ++i) { const double from = now(); core::cores_product(K, M, N, xs.data(), ws.data(), y.data()); best = std::min(best, now() - from); }
            size_t off = 0, beyond = 0;
            for (size_t j = 0; j < y.size(); ++j) if (j < size_t(N)*size_t(M)) off += y[j] != want[j]; else beyond += y[j] != __fp16(-7);
            if (M > 1000 || off || beyond) printf("%d x %d, %4d tokens: %6.2f ms, %.1f us for a token, %zu differences, %zu written behind the end\n", K, M, N, best, best/N*1e3, off, beyond);
            good = good && !off && !beyond;
        }
    }
    printf(good ? "ok\n" : "NOT the same\n");
    return !good;
}
