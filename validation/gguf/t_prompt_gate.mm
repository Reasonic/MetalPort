// Model-free screen: Q6_K 256 -> 4 x 2048 gate projection, sigmoid, product with the stream and mean over streams.
// "ref" repeats the engine's fused kernel. The others change tile shapes, unpack the weights once into device memory
// (time included), or finish the product where the gates lie in registers. Every output bit is compared with ref.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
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
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
struct block_q6_K { uchar ql[128]; uchar qh[64]; char scales[16]; half d; };
// Unpacking as in the engine (llama.cpp's dequantize_q6_K for half4x4).
static void unpack(device const block_q6_K * xb, short il, thread half4x4 & reg) {
    const half d_all = xb->d;
    device const ushort * ql = (device const ushort *)xb->ql, * qh = (device const ushort *)xb->qh;
    device const char * scales = xb->scales;
    ql += 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh += 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2*(il/2)];
    il = (il/2) & 3;
    const uint kmask1 = il > 1 ? (il > 2 ? 0xC0C0C0C0 : 0x30303030) : (il > 0 ? 0x0C0C0C0C : 0x03030303), kmask2 = il > 1 ? 0xF0F0F0F0 : 0x0F0F0F0F;
    const float ml = d_all*sc*32.f, dl0 = d_all*sc, dl1 = dl0/256.f, dl2 = dl0/(256.f*256.f), dl3 = dl0/(256.f*256.f*256.f);
    const uchar shr_h = il > 2 ? 2 : 0, shl_h = il > 1 ? 0 : (il > 0 ? 2 : 4), shr_l = il > 1 ? 4 : 0;
    for (int i = 0; i < 4; ++i) {
        const uint low = (ql[2*i] | (uint)(ql[2*i+1] << 16)) & kmask2, high = (qh[2*i] | (uint)(qh[2*i+1] << 16)) & kmask1;
        const uint x = ((high << shl_h) >> shr_h) | (low >> shr_l);
        reg[i][0] = (half)(dl0*((half)(x & 0xFF)) - ml);
        reg[i][1] = (half)(dl1*((float)(x & 0xFF00)) - ml);
        reg[i][2] = (half)(dl2*((float)(x & 0xFF0000)) - ml);
        reg[i][3] = (half)(dl3*((float)(x & 0xFF000000)) - ml);
    }
}
#define ARGS constant int4 & dims [[buffer(0)]], device const block_q6_K * weights [[buffer(1)]], device float * tokens [[buffer(2)]], \
    device const float4 * hidden [[buffer(3)]], device float4 * dst [[buffer(4)]], constant float & scale [[buffer(5)]], \
    device half * wide [[buffer(6)]], threadgroup char * scratch [[threadgroup(0)]], uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]
kernel void ref(ARGS) {
    constexpr int batch = 64;
    const int kdim = dims.x, width = dims.y, count = dims.z, start = tile.x*batch, column = tile.y*64;
    threadgroup half * unpacked = (threadgroup half *)scratch;
    threadgroup float4 * gates = (threadgroup float4 *)scratch;
    auto w = tensor(unpacked, dextents<int, 2>(32, 64));
    auto b = tensor(tokens, dextents<int, 2>(kdim, count));
    matmul2d<matmul2d_descriptor(batch, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    float4 mixed[batch/8] = {};
    for (int h = 0; h < dims.w; ++h) {
        const device block_q6_K * row = weights + (h*width + column + lane/2)*(kdim/256);
        auto acc = mm.get_destination_cooperative_tensor<decltype(b), decltype(w), float>();
        for (int k = 0; k < kdim; k += 32) {
            half4x4 pack;
            unpack(row + k/256, k/16%16 + lane%2, pack);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup half4x4 *)(unpacked + 16*lane) = pack;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto x = tensor(tokens + ulong(start)*kdim + k, dextents<int, 2>(32, count - start), array<int, 2>({1, kdim}));
            mm.run(x, w, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc.store(tensor((threadgroup float *)scratch, dextents<int, 2>(64, batch)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (int i = 0; i < batch/8; ++i) {
            const int t = start + i*8 + lane/16;
            if (t < count) {
                const ulong offset = (ulong(t)*dims.w + h)*(width/4) + column/4 + lane%16;
                mixed[i] = fma(hidden[offset], 1.0f/(1.0f + exp(-gates[i*128 + lane])), mixed[i]);
            }
        }
    }
    FOR_UNROLL (int i = 0; i < batch/8; ++i) { const int t = start + i*8 + lane/16; if (t < count) dst[ulong(t)*(width/4) + column/4 + lane%16] = scale*mixed[i]; }
}
kernel void expand(constant int4 & dims [[buffer(0)]], device const block_q6_K * weights [[buffer(1)]], device half4x4 * wide [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    half4x4 t; unpack(weights + i/16, short(i%16), t); wide[i] = t;
}
template<int T, int F, int S, int KS, bool REG>
kernel void mix(ARGS) {
    const int kdim = dims.x, width = dims.y, count = dims.z, start = tile.x*T, column = tile.y*F;
    threadgroup float4 * gates = (threadgroup float4 *)scratch;
    matmul2d<matmul2d_descriptor(T, F, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> mm;
    auto b = tensor(tokens, dextents<int, 2>(KS, T), array<int, 2>({1, kdim}));
    auto w0 = tensor(wide, dextents<int, 2>(KS, F), array<int, 2>({1, kdim}));
    auto acc = mm.template get_destination_cooperative_tensor<decltype(b), decltype(w0), float>();
    constexpr int NT = 32*S, EACH = T*F/4/NT;
    auto total = mm.template get_destination_cooperative_tensor<decltype(b), decltype(w0), float>();
    float4 mixed[EACH] = {};
    if (REG) FOR_UNROLL (ushort i = 0; i < total.get_capacity(); ++i) if (total.is_valid_element(i)) total[i] = 0;
    for (int h = 0; h < dims.w; ++h) {
        FOR_UNROLL (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
        for (int k = 0; k < kdim; k += KS) {
            auto x = tensor(tokens + ulong(start)*kdim + k, dextents<int, 2>(KS, count - start), array<int, 2>({1, kdim}));
            auto w = tensor(wide + ulong(h*width + column)*kdim + k, dextents<int, 2>(KS, F), array<int, 2>({1, kdim}));
            mm.run(x, w, acc);
        }
        if (REG) {
            FOR_UNROLL (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) {
                auto p = acc.get_multidimensional_index(i);
                const int t = start + p[1];
                if (t < count) total[i] = fma(((device const float *)hidden)[(ulong(t)*dims.w + h)*width + column + p[0]], 1.0f/(1.0f + exp(-acc[i])), total[i]);
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            acc.store(tensor((threadgroup float *)scratch, dextents<int, 2>(F, T)));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (int i = 0; i < EACH; ++i) {
                const int at = i*NT + lane, t = start + at/(F/4);
                if (t < count) mixed[i] = fma(hidden[(ulong(t)*dims.w + h)*(width/4) + column/4 + at%(F/4)], 1.0f/(1.0f + exp(-gates[at])), mixed[i]);
            }
        }
    }
    if (REG) {
        FOR_UNROLL (ushort i = 0; i < total.get_capacity(); ++i) if (total.is_valid_element(i)) {
            auto p = total.get_multidimensional_index(i);
            const int t = start + p[1];
            if (t < count) ((device float *)dst)[ulong(t)*width + column + p[0]] = scale*total[i];
        }
    } else FOR_UNROLL (int i = 0; i < EACH; ++i) { const int at = i*NT + lane, t = start + at/(F/4); if (t < count) dst[ulong(t)*(width/4) + column/4 + at%(F/4)] = scale*mixed[i]; }
}
#define V(T, F, S, K, R) template [[host_name("mix_" #T "_" #F "_" #S "_" #K "_" #R)]] kernel decltype(mix<T, F, S, K, R>) mix<T, F, S, K, R>;
@LIST@
)METAL";
int main(int argc, char ** argv) { @autoreleasepool {
    const int K = 256, W = 2048, N = 2048, H = 4, L = 6;
    std::string list; std::vector<std::vector<int>> kinds{{64, 64, 4, 32, 0}};
    for (int i = 1; i < argc; ++i) { std::vector<int> v(5); if (sscanf(argv[i], "%d,%d,%d,%d,%d", &v[0], &v[1], &v[2], &v[3], &v[4]) != 5) return 2; kinds.push_back(v); char b[80]; snprintf(b, 80, "V(%d, %d, %d, %d, %d)\n", v[0], v[1], v[2], v[3], v[4]); list += b; }
    std::string src = SOURCE; src.replace(src.find("@LIST@"), 6, list);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); NSError * error = nil;
    MTLCompileOptions * options = [MTLCompileOptions new]; options.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:options error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](NSString * n) { auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&error]; if (!p) { fprintf(stderr, "%s\n", n.UTF8String); exit(1); } return p; };
    std::vector<id<MTLComputePipelineState>> ps;
    for (size_t g = 0; g < kinds.size(); ++g) { auto & v = kinds[g]; ps.push_back(pipe(g ? [NSString stringWithFormat:@"mix_%d_%d_%d_%d_%d", v[0], v[1], v[2], v[3], v[4]] : @"ref")); }
    id<MTLComputePipelineState> expand = pipe(@"expand");
    auto buf = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    NSMutableArray<id<MTLBuffer>> * w = [NSMutableArray new], * x = [NSMutableArray new], * h = [NSMutableArray new], * o = [NSMutableArray new];
    std::mt19937 rng(9); std::normal_distribution<float> normal;
    for (int l = 0; l < L; ++l) {
        [w addObject:buf(size_t(W)*H*210)]; [x addObject:buf(size_t(N)*K*4)]; [h addObject:buf(size_t(N)*H*W*4)]; [o addObject:buf(size_t(N)*W*4)];
        uint8_t * p = (uint8_t *)w[l].contents;
        for (int r = 0; r < W*H; ++r, p += 210) { for (int i = 0; i < 192; ++i) p[i] = rng(); for (int i = 192; i < 208; ++i) p[i] = int8_t(rng()%128); const uint16_t d = 0x0800 + rng()%1024; memcpy(p + 208, &d, 2); }
        for (int i = 0; i < N*K; ++i) ((float *)x[l].contents)[i] = 0.3f*normal(rng);
        std::vector<float> pool(65537); for (auto & v : pool) v = normal(rng);
        for (size_t i = 0; i < size_t(N)*H*W; ++i) ((float *)h[l].contents)[i] = pool[i%65537];
    }
    id<MTLBuffer> wide = buf(size_t(W)*H*K*2); id<MTLCommandQueue> queue = [dev newCommandQueue];
    std::vector<std::vector<uint8_t>> ref(L); std::vector<std::vector<double>> times(kinds.size()); std::vector<long> bad(kinds.size());
    const int dims[4] = {K, W, N, H}; const float scale = 0.25f;
    for (int round = -1; round < 7; ++round) for (size_t j = 0; j < kinds.size(); ++j) {
        const size_t g = round < 0 ? j : (j + round)%kinds.size(); auto & v = kinds[g];
        id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (int l = 0; l < L; ++l) {
            if (round < 0) memset(o[l].contents, 0x7f, o[l].length);
            [e setBytes:dims length:16 atIndex:0]; [e setBuffer:w[l] offset:0 atIndex:1]; [e setBuffer:x[l] offset:0 atIndex:2]; [e setBuffer:h[l] offset:0 atIndex:3];
            [e setBuffer:o[l] offset:0 atIndex:4]; [e setBytes:&scale length:4 atIndex:5]; [e setBuffer:wide offset:0 atIndex:6]; [e setThreadgroupMemoryLength:std::max(16384, v[0]*v[1]*4) atIndex:0];
            if (g) { [e setComputePipelineState:expand]; [e dispatchThreads:MTLSizeMake(W*H*16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; }
            [e setComputePipelineState:ps[g]]; [e dispatchThreadgroups:MTLSizeMake((N + v[0] - 1)/v[0], W/v[1], 1) threadsPerThreadgroup:MTLSizeMake(32*v[2], 1, 1)];
        }
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
        if (round >= 0) { times[g].push_back(1000*(cb.GPUEndTime - cb.GPUStartTime)/L); continue; }
        for (int l = 0; l < L; ++l) { const uint8_t * y = (uint8_t *)o[l].contents; if (!g) ref[l].assign(y, y + o[l].length); for (size_t i = 0; i < ref[l].size(); i += 4) bad[g] += memcmp(y + i, &ref[l][i], 4) != 0; }
    }
    for (size_t g = 0; g < kinds.size(); ++g) { auto & t = times[g]; std::sort(t.begin(), t.end()); auto & v = kinds[g]; printf("gate %s T%d F%d S%d K%d reg%d  %.3f ms (min %.3f)  different %ld  finite sample %g\n", g ? "staged" : "ref   ", v[0], v[1], v[2], v[3], v[4], t[t.size()/2], t[0], bad[g], ((float *)o[0].contents)[12345]); }
} }
