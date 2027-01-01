// The INT8 products of muse/long_unit.metal with made-up weights: right sums, and how fast each size of a threadgroup is. t_long_unit KERNELS. 0.4 GB, no model.
// At 256, 512 and 1,024 tokens: weights opened in the kernel against INT8 weights in memory, in turns. The time of writing those is not in it.
#include "../../../metalport/gguf/core/lanes.h"
#include "../../../metalport/gguf/core/engine.h"
#include "../../../metalport/gguf/core/units.h"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <time.h>
#include <string>
#include <vector>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 2) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    core::Engine engine({argv[1], std::string(argv[1]) + "/muse"});
    if (!engine.chip.unit) { printf("no matrix unit in this GPU\n"); return 0; }
    struct Unit { int K, M, N, most, group, row, pitch, halves, first; };
    std::mt19937 dice(3);
    bool good = true;
    const auto room = [&](size_t bytes) { return core::Span{[engine.chip.device newBufferWithLength:bytes options:MTLResourceStorageModeShared], 0}; };
    for (const auto & [K, M, most, group] : {std::array{6656, 4096, 64, 1024}, {19968, 1536, 128, 128}}) {
        constexpr int ALL = 1024;
        const size_t k = size_t(K), m = size_t(M), l = size_t(most), lists = size_t(ALL/group);
        const auto x = room(ALL*k), w = room(m*k), packed = room(m/32*(k/256)*4224), apart = room(lists*m*l*2), large = room(ALL*l*2), steps = room(ALL*8), scales = room(m*4), out = room(ALL*m*4);
        const auto bytes = [&](const core::Span & s, size_t n) { auto * p = (int8_t *) s.buffer.contents; for (size_t i = 0; i < n; ++i) p[i] = int8_t(int(dice()%255) - 127); return p; };
        const auto * xs = bytes(x, ALL*k);
        auto * ws = (int8_t *) w.buffer.contents;
        auto * as = (__fp16 *) apart.buffer.contents, * ls = (__fp16 *) large.buffer.contents;
        auto * ss = (float *) steps.buffer.contents, * cs = (float *) scales.buffer.contents, * ys = (float *) out.buffer.contents;
        for (size_t i = 0; i < lists*m*l; ++i) as[i] = __fp16(int(dice()%255) - 127);
        for (size_t i = 0; i < ALL*l; ++i) ls[i] = __fp16(float(dice()%2000)/1000 - 1);
        for (size_t i = 0; i < ALL; ++i) { ss[2*i] = 0.01f + float(i%7)*0.001f; ss[2*i + 1] = 1 + float(i%5); }
        // Weights in the order q4.rows32, and the same in INT8 as the kernels round them (q4_rows32.metalh)
        auto * ps = (uint8_t *) packed.buffer.contents;
        for (size_t i = 0; i < m/32*(k/256)*4224; ++i) ps[i] = uint8_t(dice());
        for (size_t r = 0; r < m; ++r) {
            const auto pair = [&](size_t b) { return (__fp16 *) (ps + (r/32*(k/256) + b)*4224 + 4096) + r%32*2; };
            float top = 0;
            for (size_t b = 0; b < k/256; ++b) {
                auto * p = pair(b);
                p[0] = __fp16(0.001f + float(dice()%1000)*1e-6f); p[1] = __fp16((float(dice()%1000) - 500)*2e-6f);
                top = std::max(top, 7.5f*float(p[0]) + std::abs(float(p[1])));
            }
            cs[r] = top/127;
            for (size_t b = 0; b < k/256; ++b) {
                const float scale = pair(b)[0], minimum = 7.5f*scale - float(pair(b)[1]);
                const auto a = uint16_t(std::rint(scale*(256/cs[r]))), z = uint16_t(std::rint(128*256 + 128 - minimum*(256/cs[r])));
                for (size_t c = 0; c < 256; ++c) {
                    const uint8_t two = ps[(r/32*(k/256) + b)*4224 + c/64*1024 + r%32*32 + c%32];
                    ws[r*k + b*256 + c] = int8_t(((uint16_t(c%64 < 32 ? two & 15 : two >> 4)*a + z) >> 8 & 255) - 128);
                }
            }
        }
        {   // the processor's way to these INT8 weights
            std::vector<int8_t> mine(m*k);
            std::vector<double> ms;
            for (int i = 0; i < 6; ++i) { const double t = double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)); core::rows32_int8(ps, K, 0, M, cs, mine.data()); ms.push_back((double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) - t)*1e-6); }
            std::sort(ms.begin(), ms.end());
            const bool same = !memcmp(mine.data(), ws, m*k);
            printf("%5d x %4d unpacked by the processor: %.2f ms, %.1f GB/s written, %s\n", K, M, ms[3], double(m*k)/ms[3]*1e-6, same ? "the same bytes" : "OTHER BYTES");
            good = good && same;
        }
        for (const int N : {1024, 512, 256, 190, 1000}) for (int turn = 0; turn < (N == 1024 ? 1 : 2); ++turn) for (const char * size : {"open", "256_32_4", "128_64_4", "128_32_2", "64_64_2", "128_32_4", "256_64_8", "64_32_1"}) for (const char * order : {"", "t"}) {
            int T = 256, R = 32, S = 4;
            const bool open = !strcmp(size, "open"), today = !strcmp(size, K > 8192 ? "128_64_4" : "256_32_4") && !*order;
            if (!open) sscanf(size, "%d_%d_%d", &T, &R, &S);
            if ((!open && T > group) || (open && *order) || (N != 1024 && !open && !today)) continue;
            std::vector<double> ms;
            core::Passes p(engine.queue, engine.fence, [&](std::string_view f) { return engine.pipeline(f, 1); }, 2);
            const std::string name = std::string("long_unit_") + size + order;
            memset(ys, 0, size_t(N)*m*4);
            for (int i = 0; i < 6; ++i) {
                p.times.clear();
                if (open) {
                    const auto tiles = [&](int some, int first, int count) {
                        p.step("product", ("long_open_" + std::to_string(some) + (K > 8192 ? "_lists" : "")).c_str(), {packed, x, apart, large, steps, scales, out}, MTLSizeMake(size_t(count), size_t(M/32), 1), MTLSizeMake(128, 1, 1), Unit{K, M, N, most, group, 0, M, 0, first});
                    };
                    if (N >= 256) tiles(256, 0, N/256);
                    if (N%256) tiles((N%256 + 63)/64*64, N/256*256, 1);
                } else p.step("product", name.c_str(), {w, x, apart, large, steps, scales, out}, MTLSizeMake(size_t((N + T - 1)/T*(M/R)), 1, 1), MTLSizeMake(size_t(S*32), 1, 1), Unit{K, M, N, most, group, 0, M, 0, 0});
                p.finish();
                ms.push_back((p.times[0].to - p.times[0].from)*1e3);
            }
            std::sort(ms.begin(), ms.end());
            double far = 0, unexplained = 0;
            int ties = 0;
            for (int i = 0; i < 400; ++i) {
                const size_t n = dice()%size_t(N), r = dice()%m;
                int sum = 0;
                double few = 0;
                for (size_t c = 0; c < k; ++c) sum += xs[n*k + c]*ws[r*k + c];
                for (size_t c = 0; c < l; ++c) few += double(ls[n*l + c])*double(as[(n/size_t(group)*m + r)*l + c]);
                const double want = (sum*double(ss[2*n]) + few*double(ss[2*n + 1]))*double(cs[r]), off = std::abs(double(ys[n*m + r]) - want);
                far = std::isfinite(off) ? std::max(far, off/(std::abs(want) + 0.1)) : 1e9;
                if (!open || off/(std::abs(want) + 0.1) < 2e-5) { if (open) unexplained = std::max(unexplained, off/(std::abs(want) + 0.1)); continue; }
                // Is it a weight's factor or offset that lies between two whole numbers, to within the rounding of FP32, and went the other way in the kernel?
                struct Way { double change; std::string what; };
                std::vector<Way> ways;
                for (size_t b = 0; b < k/256; ++b) {
                    const auto * p = (const __fp16 *) (ps + (r/32*(k/256) + b)*4224 + 4096) + r%32*2;
                    const double scale = p[0], to_codes = 256/double(cs[r]), factor = scale*to_codes, offset = 128*256 + 128 - (7.5*scale - double(p[1]))*to_codes;
                    for (const bool first : {true, false}) {
                        const double v = first ? factor : offset, between = std::abs(v - std::floor(v) - 0.5);
                        if (between > (first ? 2e-4 : 6e-3)) continue;      // FP32 holds these numbers to 2^-13 and 2^-8
                        const auto a = uint16_t(std::rint(float(p[0])*(256/cs[r]))), z = uint16_t(std::rint(128*256 + 128 - (7.5f*float(p[0]) - float(p[1]))*(256/cs[r])));
                        for (const int step : {-1, 1}) {
                            long sum = 0; int others = 0;
                            for (size_t c = 0; c < 256; ++c) {
                                const uint8_t two = ps[(r/32*(k/256) + b)*4224 + c/64*1024 + r%32*32 + c%32];
                                const auto code = uint16_t(c%64 < 32 ? two & 15 : two >> 4);
                                const int w = int8_t(((code*uint16_t(a + (first ? step : 0)) + uint16_t(z + (first ? 0 : step))) >> 8 & 255) - 128), d = w - ws[r*k + b*256 + c];
                                sum += long(d)*xs[n*k + b*256 + c]; others += d != 0;
                            }
                            if (others) { char text[200]; snprintf(text, sizeof text, "%s %.6f in row %zu, inputs %zu on: %d of 256 weights differ by 1", first ? "factor" : "offset", v, r, b*256, others); ways.push_back({double(sum)*ss[2*n]*cs[r], text}); }
                        }
                    }
                }
                double least = off; std::string how;
                for (size_t i = 0; i < ways.size(); ++i) {
                    const double one = std::abs(double(ys[n*m + r]) - want - ways[i].change);
                    if (one < least) { least = one; how = ways[i].what; }
                    for (size_t j = 0; j < i; ++j) { const double two = std::abs(double(ys[n*m + r]) - want - ways[i].change - ways[j].change); if (two < least) { least = two; how = ways[i].what + " and " + ways[j].what; } }
                }
                unexplained = std::max(unexplained, least/(std::abs(want) + 0.1));
                if (ties++ < 2) printf("    a sum is off by %.2e of %.3f. With %s it is off by %.1e\n", off, want, how.empty() ? "no tie" : how.c_str(), least);
            }
            printf("%4d tokens, %5d x %4d, %8s%-2s %.2f ms, best %.2f, %.1f T products/s, error %.1e\n", N, K, M, size, order, ms[3], ms[0], double(N)*K*M/ms[3]*1e-9, far);
            if (open) printf("    %d of 400 sums have a weight that was rounded the other way. All others, and these with that weight, are off by at most %.1e\n", ties, unexplained);
            good = good && (open ? unexplained < 2e-5 : far < 1e-3);
        }
    }
    printf(good ? "passed\n" : "FAILED\n");
    return good ? 0 : 1;
} }
