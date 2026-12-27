// What the full-precision streams of a 4,096-token prompt piece cost: the same small operations on 32-bit and 16-bit data. Model-free. us per operation, medians.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <vector>
static const char* SRC = R"(
#include <metal_stdlib>
using namespace metal;
constant uint C = 512, H = 4;                      // 2,048 channels as vec4, 4 streams
// Residual update: stream += gate * block, then a scaled copy for the next layer. One group per token and stream, 64 threads.
kernel void post(device T4* s [[buffer(0)]], device const T4* b [[buffer(1)]], device const T* g [[buffer(2)]], device T4* n [[buffer(3)]],
                 uint2 q [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]], threadgroup float* part [[threadgroup(0)]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    device T4* p = s + (q.y*H + q.x)*C; device const T4* a = b + q.y*C; float w = g[q.y*H + q.x], sum = 0; float4 v[8];
    for (uint k = 0; k < 8; ++k) { v[k] = float4(p[i + 64*k]) + w*float4(a[i + 64*k]); p[i + 64*k] = T4(v[k]); sum += dot(v[k], v[k]); }
    part[sg] = simd_sum(sum); threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = 0; for (uint k = 0; k < nsg; ++k) all += part[k];
    float r = rsqrt(all/2048 + 1e-6f); device T4* o = n + (q.y*H + q.x)*C;
    for (uint k = 0; k < 8; ++k) o[i + 64*k] = T4(v[k]*r);
}
kernel void postonly(device T4* s [[buffer(0)]], device const T4* b [[buffer(1)]], device const T* g [[buffer(2)]], uint2 q [[thread_position_in_grid]]) {
    uint k = q.x*4, t = q.y/H; float w = g[q.y];
    for (uint j = 0; j < 4; ++j) s[q.y*C + k + j] = T4(float4(s[q.y*C + k + j]) + w*float4(b[t*C + k + j]));
}
kernel void copy(device T4* s [[buffer(0)]], device T4* n [[buffer(3)]], uint i [[thread_position_in_grid]]) { for (uint k = 0; k < 4; ++k) n[4*i + k] = s[4*i + k]; }
// Depthwise convolution of 4 rows with SiLU, 8,192 channels, token by token.
kernel void conv(device const T4* s [[buffer(0)]], device const T4* w [[buffer(1)]], device T4* n [[buffer(3)]], uint2 q [[thread_position_in_grid]]) {
    for (uint j = 0; j < 4; ++j) { uint c = q.x*4 + j; float4 a = 0;
        for (uint k = 0; k < 4; ++k) a += float4(s[(max(q.y, 3u) - 3 + k)*2048 + c])*float4(w[k*2048 + c]);
        n[q.y*2048 + c] = T4(a/(1 + exp(-a))); }
}
kernel void gate(device const T4* s [[buffer(0)]], device const T4* b [[buffer(1)]], device T4* n [[buffer(3)]], uint i [[thread_position_in_grid]]) { for (uint k = 0; k < 4; ++k) n[4*i + k] = T4(float4(s[4*i + k])*float4(b[4*i + k])); }
// Weighted sum of the 8 chosen experts.
kernel void combine(device const T4* s [[buffer(0)]], device const T* g [[buffer(2)]], device T4* n [[buffer(3)]], uint2 q [[thread_position_in_grid]]) {
    for (uint j = 0; j < 4; ++j) { uint c = q.x*4 + j; float4 a = 0;
        for (uint e = 0; e < 8; ++e) a += float(g[q.y*8 + e])*float4(s[(q.y*8 + e)*C + c]);
        n[q.y*C + c] = T4(a); }
}
)";
int main() { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; const size_t N = 4096;
    printf("device %s\n%-46s %10s %10s %10s %8s\n", d.name.UTF8String, "operation, 4,096 tokens", "float us", "half us", "bfloat us", "ratio");
    struct Op { const char *name, *fn; MTLSize grid; bool groups; };
    std::vector<Op> ops = {{"residual update + scaled copy", "post", MTLSizeMake(4, N, 1), true}, {"residual update alone", "postonly", MTLSizeMake(128, 4*N, 1), false},
        {"copy 8,192 x 4,096", "copy", MTLSizeMake(512*N, 1, 1), false}, {"convolution + SiLU 8,192 x 4,096", "conv", MTLSizeMake(512, N, 1), false},
        {"product 4,096 x 4,096", "gate", MTLSizeMake(256*N, 1, 1), false}, {"weighted sum of 8 experts", "combine", MTLSizeMake(128, N, 1), false}};
    const char* types[3] = {"float", "half", "bfloat"}; std::vector<std::vector<double>> med(ops.size(), std::vector<double>(3));
    id<MTLComputePipelineState> pipe[3][8]; id<MTLBuffer> buf[4];
    size_t sizes[4] = {8*2048*N*4, 8192*N*4, 8*N*4, 8192*N*4};
    for (int i = 0; i < 4; ++i) { buf[i] = [d newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared]; memset(buf[i].contents, 0, sizes[i]); }
    for (int t = 0; t < 3; ++t) { MTLCompileOptions* o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion3_2; NSError* e = nil;
        NSString* s = [[NSString stringWithUTF8String:SRC] stringByReplacingOccurrencesOfString:@"#include <metal_stdlib>" withString:[NSString stringWithFormat:@"#include <metal_stdlib>\n#define T %s\n#define T4 %s4", types[t], types[t]]];
        id<MTLLibrary> lib = [d newLibraryWithSource:s options:o error:&e]; if (!lib) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
        for (size_t k = 0; k < ops.size(); ++k) { pipe[t][k] = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:ops[k].fn]] error:&e]; if (!pipe[t][k]) { printf("%s\n", e.localizedDescription.UTF8String); return 1; } } }
    std::vector<std::vector<std::vector<double>>> all(ops.size(), std::vector<std::vector<double>>(3));
    for (int r = 0; r < 12; ++r) for (size_t k = 0; k < ops.size(); ++k) for (int u = 0; u < 3; ++u) { int t = (u + r)%3; @autoreleasepool {
        id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [c computeCommandEncoder]; [e setComputePipelineState:pipe[t][k]];
        for (int i = 0; i < 4; ++i) [e setBuffer:buf[i] offset:0 atIndex:i]; [e setThreadgroupMemoryLength:64 atIndex:0];
        const int reps = 20;
        for (int i = 0; i < reps; ++i) { if (ops[k].groups) [e dispatchThreadgroups:ops[k].grid threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; else [e dispatchThreads:ops[k].grid threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(128, ops[k].grid.width), 1, 1)]; [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
        [e endEncoding]; [c commit]; [c waitUntilCompleted]; if (c.status != MTLCommandBufferStatusCompleted) { printf("FAILED\n"); return 1; }
        if (r > 1) all[k][t].push_back(1e6*(c.GPUEndTime - c.GPUStartTime)/reps); } }
    for (size_t k = 0; k < ops.size(); ++k) { for (int t = 0; t < 3; ++t) { auto& v = all[k][t]; std::sort(v.begin(), v.end()); med[k][t] = v[v.size()/2]; }
        printf("%-46s %10.1f %10.1f %10.1f %8.2f\n", ops[k].name, med[k][0], med[k][1], med[k][2], med[k][1]/med[k][0]); }
}}
