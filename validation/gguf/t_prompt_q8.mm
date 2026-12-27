// Model-free screen: Q8_0 projections with few outputs and wide FP32 inputs (8192 -> 260, 2048 tokens).
// Every output of every variant is compared bit for bit with the current kernel's loop (ref).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
static const char * SOURCE = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct block_q8_0 { half d; int8_t qs[32]; };
struct Args { int K, M, N, base; };
static inline half4x4 unpack(device const block_q8_0 * b, int il) {
    device const packed_char4 * qs = (device const packed_char4 *)b->qs;
    const float d = b->d;
    float4x4 r;
    for (int i = 0; i < 4; ++i) r[i] = float4(qs[4*il + i])*d;
    return half4x4(r);
}
kernel void expand(constant Args & a [[buffer(0)]], device const block_q8_0 * w [[buffer(1)]], device half4x4 * out [[buffer(2)]],
        uint at [[thread_position_in_grid]]) { out[at] = unpack(w + at/2, at%2); }

// MODE bit 0: weights already unpacked in device memory. Bit 1: normalize inputs while loading them.
template<int R, int T, int S, int KS, int MODE>
kernel void project(constant Args & a [[buffer(0)]], device const block_q8_0 * w [[buffer(1)]], device float * x [[buffer(2)]],
        device float * dst [[buffer(3)]], device half * wide [[buffer(4)]], device const float * scale [[buffer(5)]],
        device const float4 * gamma [[buffer(6)]], threadgroup half * sa [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort me [[thread_index_in_threadgroup]]) {
    constexpr bool DEV = MODE & 1, FOLD = MODE & 2;
    constexpr int NT = 32*S;
    const int ra = a.base + tg.y*R, rb = tg.x*T, K = a.K;
    threadgroup float * sx = (threadgroup float *)(sa + (DEV ? 0 : R*KS));
    matmul2d<matmul2d_descriptor(T, R, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> mm;
    auto tw = tensor(sa, dextents<int, 2>(KS, R));
    auto tx = tensor(x, dextents<int, 2>(KS, T), array<int, 2>({1, K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    constexpr int WI = R*KS/16, XI = T*KS/4;
    for (int k = 0; k < K; k += KS) {
        half4x4 part[(WI + NT - 1)/NT];
        float4 in[(XI + NT - 1)/NT];
        if (!DEV) FOR_UNROLL (int j = 0; j < (WI + NT - 1)/NT; ++j) {
            const int i = me + j*NT;
            if (i < WI) { const int r = min(ra + i/(KS/16), a.M - 1), q = k/16 + i%(KS/16); part[j] = unpack(w + r*(K/32) + q/2, q%2); }
        }
        if (FOLD) FOR_UNROLL (int j = 0; j < (XI + NT - 1)/NT; ++j) {
            const int i = me + j*NT;
            if (i < XI) { const int n = rb + i/(KS/4), q = k/4 + i%(KS/4);
                in[j] = (((device const float4 *)x)[n*(K/4) + q]*scale[n*4 + q/512])*gamma[q]; }
        }
        if (!DEV || FOLD) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!DEV) FOR_UNROLL (int j = 0; j < (WI + NT - 1)/NT; ++j) { const int i = me + j*NT; if (i < WI) ((threadgroup half4x4 *)sa)[i] = part[j]; }
        if (FOLD) FOR_UNROLL (int j = 0; j < (XI + NT - 1)/NT; ++j) { const int i = me + j*NT; if (i < XI) ((threadgroup float4 *)sx)[i] = in[j]; }
        if (!DEV || FOLD) threadgroup_barrier(mem_flags::mem_threadgroup);
        auto di = tensor(x + k + ulong(rb)*K, dextents<int, 2>(KS, T), array<int, 2>({1, K}));
        auto dw = tensor(wide + k + ulong(ra)*K, dextents<int, 2>(KS, R), array<int, 2>({1, K}));
        auto si = tensor(sx, dextents<int, 2>(KS, T));
        if (DEV && FOLD) mm.run(si, dw, c); else if (DEV) mm.run(di, dw, c); else if (FOLD) mm.run(si, tw, c); else mm.run(di, tw, c);
    }
    auto out = tensor(dst + ulong(rb)*a.M + ra, dextents<int, 2>(min(R, a.M - ra), min(T, a.N - rb)), array<int, 2>({1, a.M}));
    c.store(out);
}
#define V(R, T, S, K, M) template [[host_name("p_" #R "_" #T "_" #S "_" #K "_" #M)]] kernel decltype(project<R, T, S, K, M>) project<R, T, S, K, M>;
@LIST@
)METAL";
struct Args { int K, M, N, base; };
int main(int argc, char ** argv) { @autoreleasepool {
    // args: K M list of R,T,S,KS,MODE
    const int K = atoi(argv[1]), M = atoi(argv[2]), N = 2048, L = 6;
    std::string list;
    std::vector<std::vector<int>> kinds;
    for (int i = 3; i < argc; ++i) {
        // R,T,S,KS,MODE or main+tail: the tail kernel takes the rows after the last full tile and runs beside the main one
        std::vector<int> v(10);
        const int got = sscanf(argv[i], "%d,%d,%d,%d,%d+%d,%d,%d,%d,%d", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9]);
        if (got != 5 && got != 10) return 2;
        for (int j = 0; j < got; j += 5) { char b[200]; snprintf(b, sizeof b, "V(%d, %d, %d, %d, %d)\n", v[j], v[j+1], v[j+2], v[j+3], v[j+4]); if (list.find(b) == std::string::npos) list += b; }
        kinds.push_back(v);
    }
    std::string src = SOURCE;
    src.replace(src.find("@LIST@"), 6, list);
    src.insert(0, "#define FOR_UNROLL(x) _Pragma(\"clang loop unroll(full)\") for (x)\n");
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions * options = [MTLCompileOptions new];
    options.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    NSError * error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:options error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    auto buffer = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    auto pipe = [&](NSString * name) { NSError * e = nil; id<MTLFunction> f = [lib newFunctionWithName:name];
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) fprintf(stderr, "%s: %s\n", name.UTF8String, e.localizedDescription.UTF8String); return p; };
    std::mt19937 rng(7); std::normal_distribution<float> normal;
    NSMutableArray<id<MTLBuffer>> * w = [NSMutableArray new], * x = [NSMutableArray new], * xn = [NSMutableArray new], * d = [NSMutableArray new], * sc = [NSMutableArray new], * wide = [NSMutableArray new];
    id<MTLBuffer> gamma = buffer(size_t(K)*4);
    for (int i = 0; i < K; ++i) ((float *)gamma.contents)[i] = 1 + 0.2f*normal(rng);
    for (int l = 0; l < L; ++l) {
        [w addObject:buffer(size_t(M)*K/32*34)]; [x addObject:buffer(size_t(N)*K*4)]; [xn addObject:buffer(size_t(N)*K*4)];
        [d addObject:buffer(size_t(N)*M*4)]; [sc addObject:buffer(size_t(N)*4*4)]; [wide addObject:buffer(size_t(M)*K*2)];
        char * p = (char *)w[l].contents;
        for (size_t b = 0; b < size_t(M)*K/32; ++b, p += 34) { *(__fp16 *)p = 0.0004f*(1 + 0.5f*std::fabs(normal(rng))); for (int i = 0; i < 32; ++i) ((int8_t *)p)[2 + i] = int8_t(std::max(-127.f, std::min(127.f, 45*normal(rng)))); }
        for (int i = 0; i < N*4; ++i) ((float *)sc[l].contents)[i] = 0.7f + 0.1f*normal(rng);
        std::vector<float> noise(1 << 16); for (auto & v : noise) v = normal(rng);
        for (size_t i = 0; i < size_t(N)*K; ++i) {
            const float v = noise[(i*2654435761u >> 7) & 0xffff];
            ((float *)x[l].contents)[i] = v;
            ((float *)xn[l].contents)[i] = K == 8192 ? (v*((float *)sc[l].contents)[i/2048])*((float *)gamma.contents)[i%K] : v;
        }
    }
    std::vector<std::vector<float>> ref(L);
    id<MTLComputePipelineState> expand = pipe(@"expand");
    std::vector<std::vector<double>> times(kinds.size());
    std::vector<long> bad(kinds.size(), -1); std::vector<double> worst(kinds.size());
    std::vector<id<MTLComputePipelineState>> ps, tails;
    for (auto & v : kinds) { tails.push_back(v[5] ? pipe([NSString stringWithFormat:@"p_%d_%d_%d_%d_%d", v[5], v[6], v[7], v[8], v[9]]) : nil); ps.push_back(pipe([NSString stringWithFormat:@"p_%d_%d_%d_%d_%d", v[0], v[1], v[2], v[3], v[4]])); }
    
    for (int round = -1; round < 7; ++round) for (size_t j = 0; j < kinds.size(); ++j) {
        const size_t g = round < 0 ? j : (j + round)%kinds.size();
        auto & v = kinds[g];
        const int mem = ((v[4] & 1 ? 0 : v[0]*v[3]*2) + (v[4] & 2 ? v[1]*v[3]*4 : 0) + 31)/16*16;
        if (!ps[g] || mem > (int)dev.maxThreadgroupMemoryLength || v[2]*32 > (int)ps[g].maxTotalThreadsPerThreadgroup) { if (round < 0) printf("skip %zu mem %d threads %d\n", g, mem, ps[g] ? (int)ps[g].maxTotalThreadsPerThreadgroup : 0); continue; }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (int l = 0; l < L; ++l) {
            const int full = v[5] ? M/v[0]*v[0] : M;
            Args a{K, M, N, 0};
            [e setBytes:&a length:sizeof a atIndex:0]; [e setBuffer:w[l] offset:0 atIndex:1];
            if (v[4] & 1) { [e setComputePipelineState:expand]; [e setBuffer:wide[l] offset:0 atIndex:2]; [e dispatchThreads:MTLSizeMake(size_t(M)*K/16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
            [e setComputePipelineState:ps[g]];
            [e setBuffer:(v[4] & 2 ? x[l] : xn[l]) offset:0 atIndex:2]; [e setBuffer:d[l] offset:0 atIndex:3]; [e setBuffer:wide[l] offset:0 atIndex:4];
            [e setBuffer:sc[l] offset:0 atIndex:5]; [e setBuffer:gamma offset:0 atIndex:6]; [e setThreadgroupMemoryLength:mem atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((N + v[1] - 1)/v[1], (full + v[0] - 1)/v[0], 1) threadsPerThreadgroup:MTLSizeMake(32*v[2], 1, 1)];
            if (v[5]) {
                a.base = full; a.M = M;
                [e setBytes:&a length:sizeof a atIndex:0]; [e setComputePipelineState:tails[g]];
                [e setThreadgroupMemoryLength:((v[9] & 1 ? 0 : v[5]*v[8]*2) + (v[9] & 2 ? v[6]*v[8]*4 : 0) + 31)/16*16 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake((N + v[6] - 1)/v[6], (M - full + v[5] - 1)/v[5], 1) threadsPerThreadgroup:MTLSizeMake(32*v[7], 1, 1)];
            }
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (round < 0) for (int l = 0; l < L; ++l) memset(d[l].contents, 0, d[l].length);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
        if (round >= 0) { times[g].push_back(1000*(cb.GPUEndTime - cb.GPUStartTime)/L); continue; }
        bad[g] = 0;
        for (int l = 0; l < L; ++l) {
            const float * o = (const float *)d[l].contents;
            if (g == 0) ref[l].assign(o, o + size_t(N)*M);
            double err = 0, all = 0;
            for (size_t i = 0; i < size_t(N)*M; ++i) { bad[g] += memcmp(o + i, &ref[l][i], 4) != 0; err += double(o[i] - ref[l][i])*(o[i] - ref[l][i]); all += double(ref[l][i])*ref[l][i]; }
            worst[g] = std::max(worst[g], std::sqrt(err/all));
        }
    }
    for (size_t g = 0; g < kinds.size(); ++g) { auto & t = times[g]; if (t.empty()) continue; std::sort(t.begin(), t.end());
        printf("%dx%d R%d T%d S%d K%d mode%d tail %d,%d,%d,%d,%d  %.3f ms (min %.3f)  different %ld  relative %.2g\n", K, M, kinds[g][0], kinds[g][1], kinds[g][2], kinds[g][3], kinds[g][4], kinds[g][5], kinds[g][6], kinds[g][7], kinds[g][8], kinds[g][9], t[t.size()/2], t[0], bad[g], worst[g]); }
} }
