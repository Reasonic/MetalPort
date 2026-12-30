// The kernels of build_t_muse_apart on the GPU, on made-up Q4_K blocks whose eight groups share one scale.
// "compile" only builds the pipelines and starts no GPU work.
// "check" compares every output with the FP64 result on small shapes. Inputs have large columns and single large values.
// "rate" times one large product: flat, apart with 64, 128 and 256 columns, with 64 and 128 for all tokens, and each stage of apart by itself. Median of nine.
//        Weights come from a new buffer, so compare the kernels with each other and not with times inside a model.
// usage: t_muse_apart apart.metal compile|check|rate      written by t_muse_apart.py
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
struct Block { __fp16 d, dmin; uint8_t scales[12], qs[128]; };
static_assert(sizeof(Block) == 144);

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 3) return 2;
    const std::string what = argv[2];
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    MTLCompileOptions * o = [MTLCompileOptions new];
    o.preprocessorMacros = @{@"GGML_METAL_HAS_TENSOR": @"1", @"GGML_METAL_HAS_BF16": @"1"};
    NSError * e = nil;
    NSString * text = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&e];
    id<MTLLibrary> l = text ? [d newLibraryWithSource:text options:o error:&e] : nil;
    if (!l) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](const char * n) {
        id<MTLFunction> f = [l newFunctionWithName:@(n)];
        id<MTLComputePipelineState> p = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) { printf("%s: %s\n", n, e ? e.localizedDescription.UTF8String : "no such function"); exit(1); }
        if (what == "compile") printf("%-28s threads %lu, threadgroup memory %lu\n", n, (unsigned long) p.maxTotalThreadsPerThreadgroup, (unsigned long) p.staticThreadgroupMemoryLength);
        return p;
    };
    auto rows = pipe("kernel_mp_flat_rows_1"), flat_in = pipe("kernel_mp_flat_inputs_1"), flat_mm = pipe("kernel_mp_flat_matmul_1"),
         sizes = pipe("kernel_mp_apart_sizes"), peaks = pipe("kernel_mp_apart_peaks"), pick = pipe("kernel_mp_apart_pick"),
         inputs = pipe("kernel_mp_apart_inputs"), matmul = pipe("kernel_mp_apart_matmul"),
         join = pipe("kernel_mp_apart_join"), weights = pipe("kernel_mp_apart_weights"), inputs_all = pipe("kernel_mp_apart_inputs_all"), matmul_all = pipe("kernel_mp_apart_matmul_all");
    if (what == "compile") return 0;

    id<MTLCommandQueue> q = [d newCommandQueue];
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    auto test = [&](int K, int M, int N, bool rate) {
        const int B = K/256, tiles = (N + 127)/128;
        auto buf = [&](size_t n) { return [d newBufferWithLength:n options:MTLResourceStorageModeShared]; };
        id<MTLBuffer> w = buf(size_t(M)*B*144), x = buf(size_t(N)*K*4), out = buf(size_t(N)*M*4), codes = buf(size_t(N)*K), large = buf(size_t(N)*512), steps = buf(size_t(N)*8),
                      scales = buf(size_t(M)*4), size = buf(size_t(N)*4), classes = buf(size_t(tiles)*K*2), bits = buf(size_t(tiles)*K/8), list = buf(size_t(tiles)*1024), apart = buf(size_t(M)*256);
        for (size_t i = 0; i < w.length; i += 4) *(uint32_t *)((uint8_t *) w.contents + i) = rng();
        for (size_t i = 0; i < size_t(M)*B; ++i) {
            auto & b = ((Block *) w.contents)[i];
            b.d = 0.002f*(1 + 0.4f*std::fabs(normal(rng))); b.dmin = b.d*(7.5f + 1.5f*normal(rng));
            for (int j = 0; j < 12; ++j) b.scales[j] = j < 8 ? 1 : 17;
        }
        auto * in = (float *) x.contents;
        for (size_t i = 0; i < size_t(N)*K; ++i) in[i] = (rate ? int32_t(rng())*0x1p-31f : normal(rng))*(i%K%509 == 3 ? 60 : 1);
        for (int n = 2; n < N; n += 3) in[size_t(n)*K + rng()%K] = 90;
        if (!rate) for (int k = 0; k < K; ++k) { in[k] = 0; in[K + k] *= 1000; }        // an empty token and a very large one
        std::vector<double> exact;
        if (!rate) {
            exact.resize(size_t(N)*M);
            double * to = exact.data();      // a block would copy the vector
            dispatch_apply(M, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t m) {
                std::vector<double> v(K);
                for (int k = 0; k < K; ++k) { const auto & b = ((Block *) w.contents)[m*B + k/256]; const int j = k%64, c = b.qs[k%256/64*32 + j%32] >> (j < 32 ? 0 : 4) & 15; v[k] = double(b.d)*c - double(b.dmin); }
                for (int n = 0; n < N; ++n) { double s = 0; for (int k = 0; k < K; ++k) s += v[k]*in[size_t(n)*K + k]; to[size_t(n)*M + m] = s; }
            });
        }
        // Stage 0 is a whole product. 1 to 7 run one stage of apart by itself on the results of the last whole product.
        auto run = [&](int most, int stage, bool all) {
            const int dims[4] = {K, M, N, most};
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            auto go = [&](int number, id<MTLComputePipelineState> p, std::initializer_list<id<MTLBuffer>> b, MTLSize groups, int threads, int m0 = 0, int m1 = 0) {
                if (stage && stage != number) return;
                [enc setComputePipelineState:p]; [enc setBytes:dims length:16 atIndex:0];
                int i = 1; for (auto one : b) [enc setBuffer:one offset:0 atIndex:i++];
                if (m0) [enc setThreadgroupMemoryLength:m0 atIndex:0];
                if (m1) [enc setThreadgroupMemoryLength:m1 atIndex:1];
                [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            };
            go(1, rows, {w, scales}, MTLSizeMake(M/64, 1, 1), 64);
            if (!most) {
                go(5, flat_in, {x, codes, steps}, MTLSizeMake(N, 1, 1), 32);
                go(6, flat_mm, {w, codes, steps, out, scales}, MTLSizeMake(tiles, M/64, 1), 128, 16384);
            } else {
                go(2, sizes, {x, size}, MTLSizeMake(N, 1, 1), 32);
                go(3, peaks, {x, size, classes}, MTLSizeMake(B, tiles, 1), 32);
                if (all) go(4, join, {classes}, MTLSizeMake(B, 1, 1), 32);
                go(4, pick, {classes, bits, list}, MTLSizeMake(all ? 1 : tiles, 1, 1), 32, 2048);
                if (all) go(7, weights, {w, list, scales, apart}, MTLSizeMake(M, 1, 1), 32);
                go(5, all ? inputs_all : inputs, {x, bits, list, codes, large, steps}, MTLSizeMake(N, 1, 1), 32);
                if (all) go(6, matmul_all, {w, codes, large, steps, apart, scales, out}, MTLSizeMake(tiles, M/64, 1), 128, 16384);
                else go(6, matmul, {w, codes, large, steps, list, scales, out}, MTLSizeMake(tiles, M/64, 1), 128, 16384, 64*most);
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { printf("%s\n", cb.error.localizedDescription.UTF8String); exit(1); }
            return (cb.GPUEndTime - cb.GPUStartTime)*1e3;
        };
        for (int way : {0, 64, 128, 256, -64, -128}) {       // below zero: the same columns for all tokens
            const int most = std::abs(way); const bool all = way < 0;
            if (!rate) {
                for (size_t i = 0; i < size_t(N)*M; ++i) ((float *) out.contents)[i] = NAN;
                run(most, 0, all);
                double sum = 0, worst = 0; bool empty = true;
                for (int n = 0; n < N; ++n) {
                    double error = 0, total = 0;
                    for (int m = 0; m < M; ++m) { const double s = exact[size_t(n)*M + m], g = ((float *) out.contents)[size_t(n)*M + m] - s; error += g*g; total += s*s; }
                    if (n == 0) { empty = error == 0; continue; }
                    sum += error/total; worst = std::isfinite(error) ? std::max(worst, error/total) : INFINITY;
                }
                printf("K %5d M %5d N %4d columns %4d: error %.2e, worst token %.2e%s\n", K, M, N, way, std::sqrt(sum/(N - 1)), std::sqrt(worst), empty ? "" : ", an empty token gave something");
                continue;
            }
            for (int stage = 0; stage < 8; ++stage) {
                if ((!most && stage > 1 && stage != 5 && stage != 6) || (stage == 7 && !all)) continue;
                std::vector<double> ms;
                for (int turn = 0; turn < 9; ++turn) ms.push_back(run(most, stage, all));
                std::sort(ms.begin(), ms.end());
                const char * names[] = {"whole product", "rows", "sizes", "peaks", "pick", "inputs", "matmul", "weights"};
                printf("K %5d M %5d N %4d columns %4d %-14s median %6.2f ms (best %.2f, worst %.2f)\n", K, M, N, way, names[stage], ms[4], ms[0], ms[8]);
            }
        }
    };
    if (what == "check") { test(1024, 256, 128, false); test(4096, 320, 257, false); test(6656, 576, 640, false); test(19968, 576, 520, false); }
    if (what == "rate") { test(6656, 19968, 2048, true); test(19968, 6656, 2048, true); test(6656, 4096, 2048, true); test(4096, 6656, 2048, true); }
} }
