// Kernels of build_t_fast_streams. "compile" only builds the pipelines and starts no GPU work. "run" chains 80 residual
// updates on made-up streams, FP32 beside 16-bit integer rows, and prints the largest differences and the time of one update.
// usage: t_fast_streams norm.metal(with its includes joined) compile|run [tokens]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError * e = nil;
    NSString * s = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&e];
    MTLCompileOptions * o = [MTLCompileOptions new];
    id<MTLLibrary> lib = [d newLibraryWithSource:s options:o error:&e];
    if (!lib) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](NSString * n) { NSError * x = nil; id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&x];
        if (!p) { printf("%s: %s\n", n.UTF8String, x.localizedDescription.UTF8String); exit(1); } return p; };
    for (NSString * n in @[@"norm_in", @"open_in", @"eight_in", @"eight_both", @"eight_out", @"open_eight_in", @"open_eight_both", @"open_eight_out"]) {
        auto p = pipe([@"kernel_mp_rows16_" stringByAppendingString:n]);
        printf("%-16s threads %lu\n", n.UTF8String, (unsigned long) p.maxTotalThreadsPerThreadgroup);
    }
    if (strcmp(argv[2], "run")) return 0;
    const int N = argc > 3 ? atoi(argv[3]) : 1024, C = 2048, R = 4*N, L = 80;
    const size_t cells = size_t(R)*C;
    auto buf = [&](size_t n) { return [d newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(7); std::normal_distribution<float> normal;
    id<MTLBuffer> x = buf(size_t(N)*C*4), g = buf(R*4), w = buf(4*C*4), start = buf(cells*4);
    for (int i = 0; i < N*C; ++i) ((float *) x.contents)[i] = normal(rng);
    for (int i = 0; i < R; ++i) ((float *) g.contents)[i] = 2/(1 + std::exp(-normal(rng)));
    for (int i = 0; i < 4*C; ++i) ((float *) w.contents)[i] = 1 + 0.1f*normal(rng);
    // A few large channels, as in trained streams, and one row of zeros.
    for (size_t i = 0; i < cells; ++i) ((float *) start.contents)[i] = i < size_t(C) ? 0 : normal(rng)*(i%C % 511 == 3 ? 300 : 1);
    id<MTLCommandQueue> q = [d newCommandQueue];
    struct Chain { id<MTLBuffer> last, copy; double us; };
    auto chain = [&](bool half) {
        id<MTLBuffer> rows[2] = {buf(cells*4), buf(cells*4)}, copy = buf(cells*4 + R*4 + 512);
        memcpy(rows[0].contents, start.contents, cells*4);
        const size_t scales = (cells*2 + 255)/256*256, steps = (cells + 255)/256*256, low = steps + (size_t(R)*4 + 255)/256*256;
        id<MTLComputePipelineState> first = pipe(half ? @"kernel_mp_rows16_eight_out" : @"kernel_mp_residual_eight"),
            mid = pipe(half ? @"kernel_mp_rows16_eight_both" : @"kernel_mp_residual_eight"), last = pipe(half ? @"kernel_mp_rows16_eight_in" : @"kernel_mp_residual_eight");
        id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLComputeCommandEncoder> k = [c computeCommandEncoder];
        const float eps = 1e-6f; const uint32_t wr = 4, streams = 4;
        for (int i = 0; i < L; ++i) {
            [k setComputePipelineState:i == 0 ? first : i == L - 1 ? last : mid];
            [k setBytes:&eps length:4 atIndex:0]; [k setBuffer:x offset:0 atIndex:1]; [k setBuffer:rows[i%2] offset:0 atIndex:2]; [k setBuffer:g offset:0 atIndex:3];
            [k setBuffer:w offset:0 atIndex:4]; [k setBuffer:rows[1 - i%2] offset:0 atIndex:5]; [k setBuffer:copy offset:0 atIndex:6];
            [k setBytes:&wr length:4 atIndex:7]; [k setBytes:&streams length:4 atIndex:8]; [k setBuffer:copy offset:steps atIndex:10]; [k setBuffer:copy offset:low atIndex:11];
            if (half) { [k setBuffer:rows[i%2] offset:scales atIndex:12]; [k setBuffer:rows[1 - i%2] offset:scales atIndex:13]; }
            [k dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(C/4, 1, 1)];
        }
        [k endEncoding]; [c commit]; [c waitUntilCompleted];
        if (c.error) { printf("%s\n", c.error.localizedDescription.UTF8String); exit(1); }
        return Chain{rows[L%2], copy, (c.GPUEndTime - c.GPUStartTime)*1e6/L};
    };
    Chain a = chain(false), b = chain(true);
    const size_t steps = (cells + 255)/256*256, low = steps + (size_t(R)*4 + 255)/256*256;
    auto joined = [&](const Chain & c, size_t i) {
        const char * p = (const char *) c.copy.contents; const int rest = ((const uint16_t *) (p + low))[i/4] >> (4*(i%4)) & 15;
        return (((const int8_t *) p)[i] + (rest - 8)/16.f)*((const float *) (p + steps))[i/C];
    };
    double worst = 0, worst_copy = 0, sum = 0, total = 0;
    for (size_t r = 0; r < size_t(R); ++r) { double top = 0, bad = 0, ctop = 0, cbad = 0;
        for (size_t i = r*C; i < (r + 1)*C; ++i) { const double u = ((float *) a.last.contents)[i], v = ((float *) b.last.contents)[i], f = joined(a, i), h = joined(b, i);
            top = std::max(top, std::fabs(u)); bad = std::max(bad, std::isfinite(v) ? std::fabs(u - v) : 1e30); ctop = std::max(ctop, std::fabs(f)); cbad = std::max(cbad, std::isfinite(h) ? std::fabs(f - h) : 1e30); sum += (u - v)*(u - v); total += u*u; }
        worst = std::max(worst, bad/std::max(top, 1e-30)); worst_copy = std::max(worst_copy, cbad/std::max(ctop, 1e-30)); }
    printf("after %d updates, %d tokens: largest stream error %.2e of the row's top, rms error %.2e, copy %.2e (one 12-bit step is %.2e)\n", L, N, worst, std::sqrt(sum/total), worst_copy, 1/2032.);
    printf("one update: 32-bit %.0f us, 16-bit %.0f us\n", a.us, b.us);
} }
