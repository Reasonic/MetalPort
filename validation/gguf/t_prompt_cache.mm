// Does keeping a stream copy in the GPU's shared cache beat writing it to memory? Synthetic, memory traffic only.
// Part 1: read and write rates against buffer size. Part 2: update and normalize four streams (A), read the normalized
// copy twice (B, C): whole prompt chunk at once, or in blocks of tokens that reuse one small copy.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <functional>
#include <vector>
static const char * SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;
kernel void rd(device const float4 * x [[buffer(0)]], device float4 * o [[buffer(1)]], uint g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    float4 s = 0; for (uint k = 0; k < 16; ++k) s += x[ulong(g)*2048 + k*128 + i];
    if (s.x == 12345) o[i] = s;
}
kernel void wr(device float4 * x [[buffer(0)]], uint g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    for (uint k = 0; k < 16; ++k) x[ulong(g)*2048 + k*128 + i] = float4(g);
}
// One group is one token and stream: 2,048 values.
kernel void A(device const float4 * r [[buffer(0)]], device const float4 * b [[buffer(1)]], device float4 * u [[buffer(2)]], device float4 * n [[buffer(3)]],
        uint g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]]) {
    const float4 v = r[ulong(g)*512 + i] + b[ulong(g/4)*512 + i]*0.5f;
    u[ulong(g)*512 + i] = v;
    n[ulong(g)*512 + i] = v*rsqrt(simd_sum(dot(v, v)) + 1);
}
kernel void B(device const float4 * n [[buffer(0)]], device float4 * o [[buffer(1)]], uint g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    float4 s = 0; for (uint k = 0; k < 16; ++k) s = fma(s, float4(0.99f), n[ulong(g)*2048 + k*128 + i]);
    if (i < 64) o[ulong(g)*64 + i] = simd_sum(s);
}
kernel void C(device const float4 * n [[buffer(0)]], device float4 * o [[buffer(1)]], uint g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    device const float4 * x = n + ulong(g)*2048 + i;
    o[ulong(g)*512 + i] = x[0]*0.3f + x[512]*0.2f + x[1024]*0.1f + x[1536]*0.7f;
}
)METAL";
int main() { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError * error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SOURCE) options:nil error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](const char * n) { return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n)] error:nil]; };
    auto rd = pipe("rd"), wr = pipe("wr"), A = pipe("A"), B = pipe("B"), C = pipe("C");
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    auto buffer = [&](size_t n) { auto b = [dev newBufferWithLength:n options:MTLResourceStorageModePrivate]; return b; };
    auto time = [&](std::function<void(id<MTLComputeCommandEncoder>)> f) {
        std::vector<double> t;
        for (int r = 0; r < 9; ++r) {
            auto cb = [queue commandBuffer]; auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            f(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            t.push_back((cb.GPUEndTime - cb.GPUStartTime)*1e3);
        }
        std::sort(t.begin(), t.end()); return t[4];
    };
    auto big = buffer(256 << 20), out = buffer(1 << 20);
    printf("size MB: read GB/s, write GB/s\n");
    for (size_t mb : {2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256}) {
        const int reps = int(std::max<size_t>(1024/mb, 4)); double v[2];
        for (int w = 0; w < 2; ++w) v[w] = double(mb << 20)*reps/1e6/time([&](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:w ? wr : rd]; [e setBuffer:big offset:0 atIndex:0]; [e setBuffer:out offset:0 atIndex:1];
            for (int i = 0; i < reps; ++i) { [e dispatchThreadgroups:MTLSizeMake((mb << 20)/32768, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
        });
        printf("%4zu: %6.0f %6.0f\n", mb, v[0], v[1]);
    }
    const int T = 2048, L = 6; const size_t row = 2048*4;
    std::vector<id<MTLBuffer>> r; for (int i = 0; i <= L; ++i) r.push_back(buffer(T*4*row));
    auto block = buffer(T*row), norm = buffer(T*4*row), small = buffer(T*1024), mixed = buffer(T*row);
    auto go = [&](id<MTLComputeCommandEncoder> e, int which, int l, int t, int n, size_t slot) {
        [e setComputePipelineState:which == 0 ? A : which == 1 ? B : C];
        if (which == 0) { [e setBuffer:r[l] offset:t*4*row atIndex:0]; [e setBuffer:block offset:t*row atIndex:1]; [e setBuffer:r[l + 1] offset:t*4*row atIndex:2]; [e setBuffer:norm offset:slot atIndex:3]; }
        else { [e setBuffer:norm offset:slot atIndex:0]; [e setBuffer:which == 1 ? small : mixed offset:t*(which == 1 ? 1024 : row) atIndex:1]; }
        [e dispatchThreadgroups:MTLSizeMake(which == 0 ? n*4 : n, 1, 1) threadsPerThreadgroup:MTLSizeMake(which == 1 ? 128 : 512, 1, 1)];
    };
    printf("ms per layer: whole chunk %.4f\n", time([&](id<MTLComputeCommandEncoder> e) {
        for (int l = 0; l < L; ++l) for (int s = 0; s < 3; ++s) { go(e, s, l, 0, T, 0); [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; } })/L);
    for (int n : {64, 128, 256, 512}) {
        const double one = time([&](id<MTLComputeCommandEncoder> e) {
            for (int l = 0; l < L; ++l) for (int t = 0; t < T; t += n) for (int s = 0; s < 3; ++s) { go(e, s, l, t, n, 0); [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; } })/L;
        const double line = time([&](id<MTLComputeCommandEncoder> e) {   // stages of different blocks overlap, three small copies
            for (int l = 0; l < L; ++l) for (int b = 0; b < T/n + 2; ++b) {
                for (int s = 0; s < 3; ++s) if (b - s >= 0 && b - s < T/n) go(e, s, l, (b - s)*n, n, size_t((b - s) % 3)*n*4*row);
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; } })/L;
        printf("blocks of %d tokens: one after another %.4f, overlapping %.4f\n", n, one, line);
    }
}}
