// Time and error of the kernels of build_t_unit_rows on one product with made-up weights, for some seconds of GPU time.
// clang++ -std=c++17 -fobjc-arc -O3 t_unit_rows.mm -framework Foundation -framework Metal -o rows
// rows SHADER.metal compile | K M ROWS,ROWS... [TURNS]       prints ms for a product (best and median), GB/s of weights and the error against FP64
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError * e = nil;
    NSString * text = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&e];
    MTLCompileOptions * o = [MTLCompileOptions new];
    if (@available(macOS 26.0, *)) o.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> lib = [d newLibraryWithSource:text options:o error:&e];
    if (!lib) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
    struct Try { std::string name; id<MTLComputePipelineState> p; int groups, out; bool compact, read, half, split; };
    std::vector<Try> tries;
    const char * only = std::getenv("ONLY");
    for (NSString * n in [lib.functionNames sortedArrayUsingSelector:@selector(compare:)]) {
        if (![n hasPrefix:@"kernel_mp_unit_r"] || (only && ![n containsString:@(only)])) continue;
        id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&e];
        if (!p) { printf("%s: %s\n", n.UTF8String, e.localizedDescription.UTF8String); return 1; }
        tries.push_back({n.UTF8String, p, atoi(n.UTF8String + n.length - 1), [n containsString:@"_o64"] ? 64 : 32, [n containsString:@"compact"] != NO, [n containsString:@"_read_"] != NO, [n containsString:@"half"] != NO, [n containsString:@"_rows_o"] == NO});
        if (!strcmp(argv[2], "compile")) printf("%s threads %lu\n", n.UTF8String, (unsigned long) p.maxTotalThreadsPerThreadgroup);
    }
    if (argc < 5) return 0;
    const int K = atoi(argv[2]), M = atoi(argv[3]), turns = argc > 5 ? atoi(argv[5]) : 15, blocks = K/256;
    std::mt19937 rng(3); std::normal_distribution<float> normal;
    auto buf = [&](size_t n) { return [d newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    id<MTLBuffer> plain = buf(size_t(M)*blocks*144), compact = buf(size_t(M)*blocks*132), x = buf(size_t(K)*16*4), halves = buf(size_t(K)*16*2), out = buf(size_t(M)*16*4);
    for (int m = 0; m < M; ++m) for (int b = 0; b < blocks; ++b) {
        auto * from = (uint8_t *) plain.contents + (size_t(m)*blocks + b)*144, * to = (uint8_t *) compact.contents + size_t(m)*blocks*132;
        const __fp16 factors[2] = {__fp16(0.0001f*(1 + rng()%9)), __fp16(0.0007f)};
        const uint8_t scale = 1 + rng()%63, low = 1 + rng()%63;
        memcpy(from, factors, 4);
        for (int j = 0; j < 4; ++j) { from[4 + j] = scale | (scale >> 4 << 6); from[8 + j] = low | (low >> 4 << 6); from[12 + j] = (scale & 15) | (low & 15) << 4; }
        for (int i = 0; i < 128; i += 4) { const uint32_t v = rng(); memcpy(from + 16 + i, &v, 4); }
        const __fp16 pair[2] = {__fp16(float(factors[0])*scale), __fp16(float(factors[1])*low)};
        memcpy(to + b*128, from + 16, 128); memcpy(to + blocks*128 + b*4, pair, 4);
    }
    for (int i = 0; i < K*16; ++i) ((float *) x.contents)[i] = normal(rng)*(i % 97 == 5 ? 30 : 1);
    for (int i = 0; i < K*16; ++i) ((__fp16 *) halves.contents)[i] = __fp16(((float *) x.contents)[i]);
    id<MTLBuffer> ones = buf(64); for (int i = 0; i < 16; ++i) ((float *) ones.contents)[i] = 1;
    std::vector<int> some;      // rows of weights to compare
    for (int i = 0; i < 40; ++i) some.push_back(i < 32 ? i : M - 1 - (i - 32)*7);
    std::vector<double> right(some.size()*16);
    for (size_t s = 0; s < some.size(); ++s) for (int c = 0; c < K; ++c) {
        const auto * from = (const uint8_t *) plain.contents + (size_t(some[s])*blocks + c/256)*144; __fp16 f[2]; memcpy(f, from, 4);
        const int at = c%256, code = from[16 + at/64*32 + at%32] >> (at%64 >= 32 ? 4 : 0) & 15;
        const double v = double(f[0])*(from[4] & 63)*code - double(f[1])*(from[8] & 63);
        for (int n = 0; n < 16; ++n) right[s*16 + n] += v*((const float *) x.contents)[n*K + c];
    }
    id<MTLCommandQueue> q = [d newCommandQueue];
    std::stringstream list(argv[4]);
    for (std::string word; std::getline(list, word, ',');) {
        const int N = atoi(word.c_str());
        std::vector<std::vector<double>> times(tries.size()); std::vector<double> error(tries.size());
        for (int turn = 0; turn < turns; ++turn) for (size_t i = 0; i < tries.size(); ++i) {
            auto & t = tries[i];
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            const int args[4] = {K, M, N, 0};
            [enc setComputePipelineState:t.p]; [enc setBytes:args length:16 atIndex:0]; [enc setBuffer:t.compact ? compact : plain offset:0 atIndex:1];
            [enc setBuffer:t.half ? halves : x offset:0 atIndex:2]; [enc setBuffer:out offset:0 atIndex:3]; [enc setBuffer:ones offset:0 atIndex:4];
            if (!t.read) [enc setThreadgroupMemoryLength:t.groups*N*t.out*4 atIndex:0];
            for (int again = 0; again < 4; ++again) [enc dispatchThreadgroups:MTLSizeMake(t.split ? M/t.out : (M + t.out*t.groups - 1)/(t.out*t.groups), 1, 1) threadsPerThreadgroup:MTLSizeMake(32*t.groups, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { printf("%s\n", cb.error.localizedDescription.UTF8String); return 1; }
            times[i].push_back((cb.GPUEndTime - cb.GPUStartTime)/4*1e3);
            if (turn || t.read) continue;
            double diff = 0, sum = 0;
            for (size_t s = 0; s < some.size(); ++s) for (int n = 0; n < N; ++n) { const double a = right[s*16 + n], b = ((const float *) out.contents)[size_t(n)*M + some[s]]; diff += (a - b)*(a - b); sum += a*a; }
            error[i] = std::sqrt(diff/sum);
        }
        for (size_t i = 0; i < tries.size(); ++i) {
            std::sort(times[i].begin(), times[i].end());
            const double best = times[i][0], bytes = double(M)*blocks*(tries[i].compact || tries[i].name.find("tiles") != std::string::npos ? 132 : 144);
            printf("%d x %d, %2d rows  %-34s best %.3f  median %.3f ms  %.0f GB/s  error %.1e\n", K, M, N, tries[i].name.c_str() + 15, best, times[i][times[i].size()/2], bytes/best/1e6, error[i]);
        }
    }
} }
