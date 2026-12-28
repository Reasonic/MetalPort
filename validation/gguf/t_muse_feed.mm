// Runs the kernels that t_muse_feed.py writes. usage: t_muse_feed SHADER.metal compile|rate
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
struct Args { int K, M, N, rows_first, base, rows; };

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    const bool only = !strcmp(argv[2], "compile");
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError * e = nil;
    MTLCompileOptions * o = [MTLCompileOptions new];
    o.preprocessorMacros = @{@"GGML_METAL_HAS_TENSOR": @"1", @"GGML_METAL_HAS_BF16": @"1"};
    NSString * text = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&e];
    id<MTLLibrary> l = text ? [d newLibraryWithSource:text options:o error:&e] : nil;
    if (!l) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](const std::string & n) {
        NSError * x = nil;
        id<MTLFunction> f = [l newFunctionWithName:@(n.c_str())];
        id<MTLComputePipelineState> p = f ? [d newComputePipelineStateWithFunction:f error:&x] : nil;
        if (!p) { printf("%s: %s\n", n.c_str(), x ? x.localizedDescription.UTF8String : "no such function"); exit(1); }
        if (only) printf("%-28s threads %lu\n", n.c_str(), (unsigned long) p.maxTotalThreadsPerThreadgroup);
        return p;
    };
    struct Line { std::string name; int tokens, threads, scratch, order; id<MTLComputePipelineState> fill, run; };
    std::vector<Line> lines;
    for (std::string type : {"int8", "float"}) {
        const int order = type == "float";          // FP32 inputs are faster with rows first
        struct Shape { const char * name, * says; int tokens, threads; };
        for (auto & s : {Shape{"128", "tile of 128", 128, 128}, {"256", "one tile of 256", 256, 128}, {"256wide", "tile of 256, 8 groups", 256, 256}, {"2x128", "two tiles of 128", 256, 128}})
            for (std::string stage : {"unit", "full"}) lines.push_back({type + " " + s.says + (stage == "unit" ? ", unit" : ""), s.tokens, s.threads, 0, order, nil, pipe("feed_" + type + "_" + s.name + "_" + stage)});
        auto fill = pipe("feed_" + type + "_fill"), run = pipe("feed_" + type + "_scratch");
        for (int rows : {256, 1024}) for (int way : {0, 1}) lines.push_back({type + " scratch " + std::to_string(rows), 128, 128, rows, way, fill, run});
    }
    if (only) return 0;

    id<MTLCommandQueue> q = [d newCommandQueue];
    auto buf = [&](size_t n) { id<MTLBuffer> b = [d newBufferWithLength:n options:MTLResourceStorageModeShared]; for (size_t i = 0; i < n; i += 4096) memset((char *) b.contents + i, int(i >> 12 & 63), std::min(n - i, size_t(4096))); return b; };
    const int N = 2048;
    for (auto shape : {std::pair<int, int>{6656, 19968}, {19968, 6656}}) {
        const int K = shape.first, M = shape.second;
        id<MTLBuffer> w = buf(size_t(M)*K/256*144), x = buf(size_t(N)*K*4), out = buf(size_t(N)*M*4), scratch = buf(size_t(1024)*K*2);
        std::vector<double> best(lines.size(), 1e9);
        for (int turn = 0; turn < 4; ++turn) for (size_t i = 0; i < lines.size(); ++i) {
            auto & k = lines[i];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];      // serial: every dispatch waits for the one before
            const int part = k.scratch ? k.scratch : M;
            for (int base = 0; base < M; base += part) {
                const Args a = {K, M, N, k.order, base, std::min(part, M - base)};
                if (k.fill) {
                    [enc setComputePipelineState:k.fill];
                    [enc setBytes:&a length:sizeof(a) atIndex:0]; [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:scratch offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(K/256, a.rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc setComputePipelineState:k.run];
                [enc setBytes:&a length:sizeof(a) atIndex:0]; [enc setBuffer:k.fill ? scratch : w offset:0 atIndex:1];
                [enc setBuffer:x offset:0 atIndex:2]; [enc setBuffer:out offset:0 atIndex:3];
                if (!k.fill) [enc setThreadgroupMemoryLength:16384 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(N/k.tokens, a.rows/64, 1) threadsPerThreadgroup:MTLSizeMake(k.threads, 1, 1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { printf("%s: %s\n", k.name.c_str(), cb.error.localizedDescription.UTF8String); return 1; }
            best[i] = std::min(best[i], cb.GPUEndTime - cb.GPUStartTime);
        }
        for (size_t i = 0; i < lines.size(); ++i) printf("K %5d M %5d  %-32s %-12s %7.2f ms  %6.0f billion products/s\n", K, M, lines[i].name.c_str(), lines[i].order ? "rows first" : "tokens first", best[i]*1e3, double(K)*M*N/best[i]/1e9);
    }
} }
