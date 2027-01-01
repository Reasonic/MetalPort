// INT8 products on the Neural Engine and the processor's matrix unit against plain whole sums, with random bytes. t_units MODELS_FOLDER
// No GPU. Fails at any difference of a processor's sum; the Neural Engine may round FP16's last place.
#include "../../../metalport/gguf/core/units.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 2) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::mt19937 dice(7);
    const auto fill = [&](int8_t * to, size_t n) { for (size_t i = 0; i < n; ++i) to[i] = int8_t(int(dice() % 255) - 127); };
    bool good = true;
    for (const auto & [K, M] : {std::pair{6656, 3840}, std::pair{19968, 1536}}) {
        constexpr int N = 1024;
        if (!core::cores_ready()) { printf("no matrix unit here\n"); break; }
        const size_t k = size_t(K);
        std::vector<int8_t> x(N*k), w(size_t(M)*k), xs(x.size()), ws(w.size());
        std::vector<__fp16> y(size_t(N)*size_t(M)), want(y.size());
        fill(x.data(), x.size()); fill(w.data(), w.size());
        core::plain_product(K, M, N, x.data(), w.data(), want.data());
        for (int i = 0; i < 4; ++i) {
            const double a = now();
            core::cores_pack(K, N, x.data(), xs.data());
            const double b = now();
            if (i == 0) core::cores_pack(K, M, w.data(), ws.data());
            const double c = now();
            core::cores_product(K, M, N, xs.data(), ws.data(), y.data());
            const double d = now();
            size_t off = 0;
            for (size_t j = 0; j < y.size(); ++j) off += y[j] != want[j];
            printf("processor %d x %d, %d tokens: %.2f ms, inputs in panels %.2f ms, %zu differences\n", K, M, N, (d - c)*1e3, (b - a)*1e3, off);
            good = good && !off;
        }
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    for (const char * name : {"6656x19968.mlmodelc", "19968x6656.mlmodelc"}) {
        core::Neural n;
        const double a = now();
        if (!n.load(std::string(argv[1]) + "/" + name)) { printf("%s can't be used on this Mac\n", name); good = false; continue; }
        printf("%s: %d tokens, %d columns, %d rows of %d, loaded in %.2f s\n", name, n.N, n.K, n.M, n.whole, now() - a);
        const auto x = core::Shared::make(device, n.N, n.K, true), w = core::Shared::make(device, n.whole, n.K, true), y = core::Shared::make(device, n.N, n.M, false);
        if (!x || !w || !y) { printf("no shared memory\n"); good = false; continue; }
        fill((int8_t *) x.base, size_t(n.N)*size_t(n.K)); fill((int8_t *) w.base, size_t(n.whole)*size_t(n.K));
        std::vector<__fp16> want(size_t(n.N)*size_t(n.M));
        core::plain_product(n.K, n.M, n.N, (const int8_t *) x.base, (const int8_t *) w.base + size_t(n.whole - n.M)*size_t(n.K), want.data());
        for (int i = 0; i < 4; ++i) {
            const double b = now();
            const bool ran = n.run(x, w, y);
            const double c = now();
            double far = 0, most = 0;
            size_t off = 0;
            for (size_t j = 0; j < want.size(); ++j) { const double d = std::abs(double(((const __fp16 *) y.base)[j]) - double(want[j])); off += d != 0; far = std::max(far, d); most = std::max(most, std::abs(double(want[j]))); }
            printf("  %.2f ms, %zu of %zu sums differ, at most %.1e of %.1e\n", (c - b)*1e3, off, want.size(), far, most);
            good = good && ran && far <= most*2e-3;
        }
    }
    printf(good ? "passed\n" : "FAILED\n");
    return good ? 0 : 1;
} }
