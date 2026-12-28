// The attention kernel of build_t_muse_attention and the stock one of the matrix unit, on made-up data in Muse's layout.
// "compile" only builds the pipelines and starts no GPU work.
// "check" compares every output with the FP64 result on small shapes, with and without a window mask.
// "rate" times one 2,048-query part of a long prompt, best of five. The line "same keys" reads the same 64 keys again and
// again: if stock is much faster there, reading keys and values limits it, and sharing the reads can help.
// usage: t_muse_attention SHADER.metal compile|check|rate
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
struct Args { int32_t ne01, ne02, ne03; uint64_t nb01, nb02, nb03; int32_t ne11, ne_12_2, ne_12_3, ns10; uint64_t nb11, nb12, nb13; int32_t ns20;
    uint64_t nb21, nb22, nb23; int32_t ne31, ne32, ne33; uint64_t nb31, nb32, nb33; int32_t ne1, ne2, ne3; float scale, max_bias, m0, m1; int32_t n_head_log2; float cap; };

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    const std::string what = argv[2];
    constexpr int D = 128, KV = 2;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    MTLCompileOptions * o = [MTLCompileOptions new];
    o.preprocessorMacros = @{@"GGML_METAL_HAS_TENSOR": @"1", @"GGML_METAL_HAS_BF16": @"1"};
    NSError * e = nil;
    id<MTLLibrary> lib = [d newLibraryWithSource:[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&e] options:o error:&e];
    if (!lib) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
    struct Kernel { const char * what; NSString * name; int heads, memory; id<MTLComputePipelineState> p; };
    std::vector<Kernel> kernels = {{"stock", @"kernel_flash_attn_ext_tensor_f16_dk128_dv128", 1, 32*128*2 + 32*64*6 + 32*4 + 16, nil},
        {"one head", @"kernel_mp_shared_attention_1", 1, 32*128*2 + 32*32*6 + 32*4 + 16, nil},
        {"two heads", @"kernel_mp_shared_attention_2", 2, 64*128*2 + 64*32*6 + 64*4 + 16, nil}};
    for (auto & k : kernels) {
        MTLFunctionConstantValues * v = [MTLFunctionConstantValues new];
        const bool yes = true, no = false;
        for (int i = 0; i < 4; ++i) [v setConstantValue:i ? &no : &yes type:MTLDataTypeBool atIndex:2200 + i];
        id<MTLFunction> f = [lib newFunctionWithName:k.name constantValues:v error:&e];
        k.p = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!k.p) { printf("%s: %s\n", k.name.UTF8String, e.localizedDescription.UTF8String); return 1; }
        if (what == "compile") printf("%-46s threads %lu, threadgroup memory %d of %lu\n", k.name.UTF8String, (unsigned long) k.p.maxTotalThreadsPerThreadgroup, k.memory, (unsigned long) d.maxThreadgroupMemoryLength);
        if (k.p.maxTotalThreadsPerThreadgroup < 256) return 1;
    }
    if (what == "compile") return 0;

    id<MTLCommandQueue> queue = [d newCommandQueue];
    auto buf = [&](size_t n) { return [d newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    auto test = [&](int N, int T, int H, int window, bool rate) {
        id<MTLBuffer> q = buf(size_t(N)*H*D*4), k = buf(size_t(T)*KV*D*2), v = buf(size_t(T)*KV*D*2), m = buf(size_t(N)*T*2), out = buf(size_t(N)*H*D*4);
        const int rows = (N + 31)/32, parts = T/64;
        id<MTLBuffer> blocks = buf(rows*parts);
        for (size_t i = 0; i < size_t(N)*H*D; ++i) ((float *) q.contents)[i] = 1.5f*normal(rng);
        for (size_t i = 0; i < size_t(T)*KV*D; ++i) { ((__fp16 *) k.contents)[i] = 1.5f*normal(rng); ((__fp16 *) v.contents)[i] = normal(rng); }
        auto * mask = (__fp16 *) m.contents;
        // The queries are the last N positions of the T keys.
        auto seen = [&](int n, int t) { const int at = T - N + n; return t <= at && (!window || t > at - window); };
        for (int n = 0; n < N; ++n) for (int t = 0; t < T; ++t) mask[size_t(n)*T + t] = seen(n, t) ? 0 : -INFINITY;
        size_t used = 0;
        for (int r = 0; r < rows; ++r) for (int b = 0; b < parts; ++b) {
            int open = 0;
            for (int n = 32*r; n < std::min(N, 32*r + 32); ++n) for (int t = 64*b; t < 64*b + 64; ++t) open += seen(n, t);
            const char kind = open == 0 ? 0 : open == 32*64 ? 2 : 1;
            ((char *) blocks.contents)[r*parts + b] = kind;
            used += kind != 0;
        }
        const float scale = 1/std::sqrt(float(D));
        std::vector<double> exact;
        double size = 0;
        if (!rate) {
            exact.assign(size_t(N)*H*D, 0);
            for (int n = 0; n < N; ++n) for (int h = 0; h < H; ++h) {
                const float * x = (const float *) q.contents + (size_t(n)*H + h)*D;
                double top = -1e30, sum = 0; std::vector<double> s(T, -1e30);
                for (int t = 0; t < T; ++t) if (seen(n, t)) {
                    double y = 0; const __fp16 * z = (const __fp16 *) k.contents + (size_t(t)*KV + h/(H/KV))*D;
                    for (int i = 0; i < D; ++i) y += double(x[i])*z[i];
                    top = std::max(top, s[t] = y*scale);
                }
                double * r = exact.data() + (size_t(n)*H + h)*D;
                for (int t = 0; t < T; ++t) if (seen(n, t)) {
                    const double p = std::exp(s[t] - top); const __fp16 * z = (const __fp16 *) v.contents + (size_t(t)*KV + h/(H/KV))*D;
                    sum += p; for (int i = 0; i < D; ++i) r[i] += p*z[i];
                }
                for (int i = 0; i < D; ++i) { r[i] /= sum; size += r[i]*r[i]; }
            }
            size = std::sqrt(size/exact.size());
        }
        for (int same = 0; same < (rate ? 2 : 1); ++same) for (auto & kernel : kernels) {
            double best = 1e9;
            for (int turn = 0; turn < (rate ? 5 : 1); ++turn) {
                memset(out.contents, 0x7f, out.length);
                Args a = {};
                a.ne01 = N; a.ne02 = H; a.ne03 = 1; a.nb01 = uint64_t(H)*D*4; a.nb02 = D*4; a.nb03 = a.nb01*N;
                a.ne11 = T; a.ne_12_2 = KV; a.ne_12_3 = 1;
                a.ns10 = a.ns20 = KV*D; a.nb11 = a.nb21 = same ? 0 : KV*D*2; a.nb12 = a.nb22 = D*2; a.nb13 = a.nb23 = uint64_t(T)*KV*D*2;
                a.ne31 = N; a.ne32 = a.ne33 = 1; a.nb31 = uint64_t(T)*2; a.nb32 = a.nb33 = a.nb31*N;
                a.ne1 = H; a.ne2 = N; a.ne3 = 1; a.scale = scale;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:kernel.p];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                int at = 1; for (id<MTLBuffer> b : {q, k, v, m, q, blocks, out}) [enc setBuffer:b offset:0 atIndex:at++];
                [enc setThreadgroupMemoryLength:(kernel.memory + 15)/16*16 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(rows, H/kernel.heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { printf("%s: %s\n", kernel.what, cb.error.localizedDescription.UTF8String); exit(1); }
                best = std::min(best, cb.GPUEndTime - cb.GPUStartTime);
            }
            if (rate) {
                printf("%-9s queries %d keys %d window %d%s: %.2f ms, %.0f billion products/s\n", kernel.what, N, T, window, same ? ", same keys" : "", best*1e3, double(used)*32*64*H*2*D/best/1e9);
                continue;
            }
            const auto * got = (const float *) out.contents;
            double sum = 0, top = 0; size_t wild = 0;
            for (size_t i = 0; i < exact.size(); ++i) { const double x = std::fabs(got[i] - exact[i]); if (!(x < 1e30)) { ++wild; continue; } sum += x*x; top = std::max(top, x); }
            printf("%-9s queries %d keys %d window %d: rms error %.2e, largest %.2e of the rms output, %zu missing\n", kernel.what, N, T, window, std::sqrt(sum/exact.size())/size, top/size, wild);
        }
    };
    if (what == "check") { test(64, 256, 4, 0, false); test(200, 1024, 8, 0, false); test(200, 1024, 8, 300, false); }
    if (what == "rate") { test(2048, 16384, 32, 0, true); test(2048, 4096, 32, 2048, true); }
} }
