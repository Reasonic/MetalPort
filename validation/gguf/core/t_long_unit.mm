// The INT8 products of muse/long_unit.metal with made-up bytes: right sums, and how fast each size of a threadgroup is. t_long_unit KERNELS. 0.4 GB, no model.
#include "../../../metalport/gguf/core/lanes.h"
#include "../../../metalport/gguf/core/engine.h"
#include <cmath>
#include <cstdio>
#include <random>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 2) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    core::Engine engine({argv[1], std::string(argv[1]) + "/muse"});
    if (!engine.chip.unit) { printf("no matrix unit in this GPU\n"); return 0; }
    struct Unit { int K, M, N, most, group, row, pitch, lines; };
    std::mt19937 dice(3);
    bool good = true;
    const auto room = [&](size_t bytes) { return core::Span{[engine.chip.device newBufferWithLength:bytes options:MTLResourceStorageModeShared], 0}; };
    for (const auto & [K, M, most, group] : {std::array{6656, 4096, 64, 1024}, {19968, 1536, 128, 128}}) {
        constexpr int N = 1024;
        const size_t k = size_t(K), m = size_t(M), l = size_t(most), lists = size_t(N/group);
        const auto x = room(N*k), w = room(m*k), apart = room(lists*m*l*2), large = room(N*l*2), steps = room(N*8), scales = room(m*4), out = room(N*m*4);
        const auto bytes = [&](const core::Span & s, size_t n) { auto * p = (int8_t *) s.buffer.contents; for (size_t i = 0; i < n; ++i) p[i] = int8_t(int(dice()%255) - 127); return p; };
        const auto * xs = bytes(x, N*k), * ws = bytes(w, m*k);
        auto * as = (__fp16 *) apart.buffer.contents, * ls = (__fp16 *) large.buffer.contents;
        auto * ss = (float *) steps.buffer.contents, * cs = (float *) scales.buffer.contents, * ys = (float *) out.buffer.contents;
        for (size_t i = 0; i < lists*m*l; ++i) as[i] = __fp16(int(dice()%255) - 127);
        for (size_t i = 0; i < N*l; ++i) ls[i] = __fp16(float(dice()%2000)/1000 - 1);
        for (size_t i = 0; i < N; ++i) { ss[2*i] = 0.01f + float(i%7)*0.001f; ss[2*i + 1] = 1 + float(i%5); }
        for (size_t i = 0; i < m; ++i) cs[i] = 0.001f*float(1 + i%3);
        for (const char * size : {"256_32_4", "128_64_4", "128_32_2", "64_64_2", "128_32_4", "256_64_8", "64_32_1"}) for (const char * order : {"", "t"}) {
            int T, R, S;
            sscanf(size, "%d_%d_%d", &T, &R, &S);
            if (T > group) continue;
            std::vector<double> ms;
            core::Passes p(engine.queue, [&](std::string_view f) { return engine.pipeline(f, 1); }, 2);
            const std::string name = std::string("long_unit_") + size + order;
            memset(ys, 0, N*m*4);
            for (int i = 0; i < 6; ++i) {
                p.times.clear();
                p.step("product", name.c_str(), {w, x, apart, large, steps, scales, out}, MTLSizeMake(size_t(N/T*(M/R)), 1, 1), MTLSizeMake(size_t(S*32), 1, 1), Unit{K, M, N, most, group, 0, M, 0});
                p.finish();
                ms.push_back((p.times[0].to - p.times[0].from)*1e3);
            }
            std::sort(ms.begin(), ms.end());
            double far = 0;
            for (int i = 0; i < 400; ++i) {
                const size_t n = dice()%N, r = dice()%m;
                int sum = 0;
                double few = 0;
                for (size_t c = 0; c < k; ++c) sum += xs[n*k + c]*ws[r*k + c];
                for (size_t c = 0; c < l; ++c) few += double(ls[n*l + c])*double(as[(n/size_t(group)*m + r)*l + c]);
                const double want = (sum*double(ss[2*n]) + few*double(ss[2*n + 1]))*double(cs[r]), off = std::abs(double(ys[n*m + r]) - want);
                far = std::isfinite(off) ? std::max(far, off/(std::abs(want) + 0.1)) : 1e9;
            }
            printf("%5d x %4d, %s%-2s %.2f ms, best %.2f, %.1f T products/s, error %.1e\n", K, M, size, order, ms[3], ms[0], double(N)*K*M/ms[3]*1e-9, far);
            good = good && far < 1e-3;
        }
    }
    printf(good ? "passed\n" : "FAILED\n");
    return good ? 0 : 1;
} }
