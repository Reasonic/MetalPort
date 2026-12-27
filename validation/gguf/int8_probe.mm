// Compare matrix-hardware input types on synthetic data. Speed screen only.
// usage: int8_probe [rounds]    One JSON line per shape and kernel.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const char * SOURCE = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct Args { int K, M, N; };
struct Q5 { half d, dmin; uchar scales[12]; uchar qh[32]; uchar qs[128]; };
constexpr constant int ROWS = 64, TOKENS = 128;

inline uchar2 factors(device const Q5 & b, int g) {
    device const uint * u = (device const uint *)b.scales;
    const uint x = g < 4 ? u[0] & 0x3f3f3f3f : (u[2] & 0x0f0f0f0f) | ((u[0] >> 2) & 0x30303030);
    const uint y = g < 4 ? u[1] & 0x3f3f3f3f : ((u[2] >> 4) & 0x0f0f0f0f) | ((u[1] >> 2) & 0x30303030);
    return uchar2(as_type<uchar4>(x)[g & 3], as_type<uchar4>(y)[g & 3]);
}
inline float4x4 decode(device const Q5 & b, int g, int offset) {
    const uchar2 f = factors(b, g);
    const float gain = float(b.d)*f.x, bias = float(b.dmin)*f.y;
    device const uint * low = (device const uint *)(b.qs + 32*(g/2) + offset);
    device const uint * high = (device const uint *)(b.qh + offset);
    float4x4 out;
    for (short v = 0; v < 4; ++v) {
        const uint lo = (low[v] >> (4*(g & 1))) & 0x0f0f0f0f, hi = (high[v] >> g) & 0x01010101;
        out[v] = gain*float4(as_type<uchar4>(lo | (hi << 4))) - bias;
    }
    return out;
}

#define HEAD constant Args & a [[buffer(0)]], device const char * w [[buffer(1)]], \
    device const char * x [[buffer(2)]], device float * dst [[buffer(3)]], \
    device const float * ws [[buffer(4)]], device const float * xs [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]
#define PLACE const int ra = tg.y*ROWS, rb = tg.x*TOKENS;

template<typename C> inline void put(thread C & c, constant Args & a, device float * dst,
        device const float * ws, device const float * xs, int ra, int rb) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        auto at = c.get_multidimensional_index(i);
        const int r = ra + int(at[0]), n = rb + int(at[1]);
        if (r < a.M && n < a.N) dst[ulong(n)*a.M + r] = float(c[i])*(ws[r]*xs[n]);
    }
}

// FP16 weights unpacked from Q5_K in threadgroup memory, FP32 activations.
kernel void fp16_q5(HEAD, threadgroup half * sa [[threadgroup(0)]]) {
    PLACE
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto tA = tensor(sa, dextents<int, 2>(64, ROWS));
    auto tB = tensor((device float *)x + ulong(rb)*a.K, dextents<int, 2>(64, TOKENS), array<int, 2>({1, a.K}));
    auto c = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    device const Q5 * row = (device const Q5 *)w + ulong(ra + t/2)*(a.K/256);
    for (int k = 0; k < a.K; k += 64) {
        float4x4 p = decode(row[k/256], k/32%8, 16*(t%2)), q = decode(row[k/256], k/32%8 + 1, 16*(t%2));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 * o = (threadgroup half4 *)(sa + (t/2)*64 + 16*(t%2));
        for (short v = 0; v < 4; ++v) { o[v] = half4(p[v]); o[v + 8] = half4(q[v]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto in = tensor((device float *)x + ulong(rb)*a.K + k, dextents<int, 2>(64, TOKENS), array<int, 2>({1, a.K}));
        mm.run(in, tA, c);
    }
    auto d = tensor(dst + ulong(rb)*a.M + ra, dextents<int, 2>(ROWS, TOKENS), array<int, 2>({1, a.M}));
    c.store(d);
}

// Same layout, but rows rounded to one INT8 scale each while unpacking.
kernel void int8_q5(HEAD, threadgroup int8_t * sa [[threadgroup(0)]]) {
    PLACE
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto tA = tensor(sa, dextents<int, 2>(64, ROWS));
    auto tB = tensor((device int8_t *)x + ulong(rb)*a.K, dextents<int, 2>(64, TOKENS), array<int, 2>({1, a.K}));
    auto c = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), int>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0;
    device const Q5 * row = (device const Q5 *)w + ulong(ra + t/2)*(a.K/256);
    const float inv = 1/ws[ra + t/2];
    for (int k = 0; k < a.K; k += 64) {
        float4x4 p = decode(row[k/256], k/32%8, 16*(t%2)), q = decode(row[k/256], k/32%8 + 1, 16*(t%2));
        char4 cp[4], cq[4];
        for (short v = 0; v < 4; ++v) { cp[v] = char4(rint(p[v]*inv)); cq[v] = char4(rint(q[v]*inv)); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup char4 * o = (threadgroup char4 *)(sa + (t/2)*64 + 16*(t%2));
        for (short v = 0; v < 4; ++v) { o[v] = cp[v]; o[v + 8] = cq[v]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto in = tensor((device int8_t *)x + ulong(rb)*a.K + k, dextents<int, 2>(64, TOKENS), array<int, 2>({1, a.K}));
        mm.run(in, tA, c);
    }
    put(c, a, dst, ws, xs, ra, rb);
}

// Weights stored in advance, one byte or one half each. No threadgroup memory.
kernel void int8_ready(HEAD) {
    PLACE
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, dynamic_extent, false, true, true,
        matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto tA = tensor((device int8_t *)w + ulong(ra)*a.K, dextents<int, 2>(a.K, ROWS), array<int, 2>({1, a.K}));
    auto tB = tensor((device int8_t *)x + ulong(rb)*a.K, dextents<int, 2>(a.K, TOKENS), array<int, 2>({1, a.K}));
    auto c = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), int>();
    mm.run(tB, tA, c);
    put(c, a, dst, ws, xs, ra, rb);
}
kernel void fp16_ready(HEAD) {
    PLACE
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, dynamic_extent, false, true, true,
        matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto tA = tensor((device half *)w + ulong(ra)*a.K, dextents<int, 2>(a.K, ROWS), array<int, 2>({1, a.K}));
    auto tB = tensor((device float *)x + ulong(rb)*a.K, dextents<int, 2>(a.K, TOKENS), array<int, 2>({1, a.K}));
    auto c = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, c);
    auto d = tensor(dst + ulong(rb)*a.M + ra, dextents<int, 2>(ROWS, TOKENS), array<int, 2>({1, a.M}));
    c.store(d);
}

// One scale per token. A threadgroup owns one token.
kernel void round_inputs(constant Args & a [[buffer(0)]], device const float4 * x [[buffer(1)]],
        device char4 * out [[buffer(2)]], device float * xs [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint q = a.K/4;
    float top = 0;
    for (uint i = lane; i < q; i += 32) top = max(top, max3(abs(x[n*q+i].x), abs(x[n*q+i].y), max(abs(x[n*q+i].z), abs(x[n*q+i].w))));
    top = simd_max(top);
    const float s = top > 0 ? top/127 : 1;
    for (uint i = lane; i < q; i += 32) out[n*q+i] = char4(rint(x[n*q+i]/s));
    if (lane == 0) xs[n] = s;
}
)METAL";

struct Args { int K, M, N; };
static float half2float(uint16_t h) { __fp16 v; memcpy(&v, &h, 2); return v; }

int main(int argc, char ** argv) { @autoreleasepool {
    const int rounds = argc > 1 ? atoi(argv[1]) : 15;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions * options = [MTLCompileOptions new];
    options.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    NSError * error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SOURCE) options:options error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](NSString * name) {
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
        if (!p) { fprintf(stderr, "%s: %s\n", name.UTF8String, error.localizedDescription.UTF8String); exit(1); }
        return p;
    };
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    auto buffer = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    const int shapes[][3] = {{2048, 12288, 2048}, {4096, 2048, 2048}, {2048, 8192, 2048}, {8192, 256, 2048}, {256, 8192, 2048}, {2048, 512, 2048}};
    NSArray * names = @[@"fp16_q5", @"int8_q5", @"fp16_ready", @"int8_ready"];
    for (auto & s : shapes) {
        Args a{s[0], s[1], s[2]};
        const size_t cells = size_t(a.K)*a.M;
        id<MTLBuffer> q5 = buffer(cells/256*176), w16 = buffer(cells*2), w8 = buffer(cells), x32 = buffer(size_t(a.K)*a.N*4);
        id<MTLBuffer> x8 = buffer(size_t(a.K)*a.N), ws = buffer(a.M*4), xs = buffer(a.N*4), dst = buffer(size_t(a.M)*a.N*4);
        // Plausible Q5_K blocks: random codes, group scales within a factor of two.
        uint8_t * b = (uint8_t *)q5.contents;
        for (size_t i = 0; i < cells/256; ++i, b += 176) {
            __fp16 d = 2e-5, m = 3.1e-4;
            memcpy(b, &d, 2); memcpy(b + 2, &m, 2);
            for (int j = 0; j < 12; ++j) b[4 + j] = 0x20 | (rng() & 0x1f);
            for (int j = 16; j < 176; j += 4) { uint32_t v = rng(); memcpy(b + j, &v, 4); }
        }
        const uint8_t * base = (const uint8_t *)q5.contents;
        float * rowscale = (float *)ws.contents;
        std::vector<float> row(a.K);
        for (int r = 0; r < a.M; ++r) {
            float top = 0;
            for (int k = 0; k < a.K; ++k) {
                const uint8_t * p = base + (size_t(r)*(a.K/256) + k/256)*176;
                uint16_t dh, mh; memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2);
                uint32_t u[3]; memcpy(u, p + 4, 12);
                const int g = k/32%8, c = k%32, j = 8*(g & 3);
                const int sc = g < 4 ? (u[0] >> j) & 63 : ((u[2] >> j) & 15) | ((u[0] >> j >> 2) & 48);
                const int mn = g < 4 ? (u[1] >> j) & 63 : ((u[2] >> j >> 4) & 15) | ((u[1] >> j >> 2) & 48);
                const int code = ((p[48 + 32*(g/2) + c] >> (4*(g & 1))) & 15) | (((p[16 + c] >> g) & 1) << 4);
                row[k] = half2float(dh)*sc*code - half2float(mh)*mn;
                top = std::max(top, std::fabs(row[k]));
            }
            rowscale[r] = top/127;
            for (int k = 0; k < a.K; ++k) {
                ((__fp16 *)w16.contents)[size_t(r)*a.K + k] = row[k];
                ((int8_t *)w8.contents)[size_t(r)*a.K + k] = (int8_t)std::nearbyint(row[k]/rowscale[r]);
            }
        }
        for (size_t i = 0; i < size_t(a.K)*a.N; ++i) ((float *)x32.contents)[i] = normal(rng);
        std::vector<std::vector<double>> times(names.count + 1);
        std::vector<std::vector<float>> outs(names.count);
        id<MTLComputePipelineState> rp = pipe(@"round_inputs");
        for (int r = -3; r < rounds; ++r) {
            for (NSUInteger v0 = 0; v0 <= names.count; ++v0) {
                const NSUInteger v = r < 0 ? v0 : (v0 + r) % (names.count + 1);
                const bool rounding = v0 == 0 && r < 0 ? true : v == names.count;
                const NSUInteger k = rounding ? names.count : (r < 0 ? v0 - 1 : v);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setBytes:&a length:sizeof a atIndex:0];
                if (k == names.count) {
                    [e setComputePipelineState:rp];
                    [e setBuffer:x32 offset:0 atIndex:1]; [e setBuffer:x8 offset:0 atIndex:2]; [e setBuffer:xs offset:0 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(a.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    NSString * name = names[k];
                    [e setComputePipelineState:pipe(name)];
                    const bool eight = [name hasPrefix:@"int8"], ready = [name hasSuffix:@"ready"];
                    [e setBuffer:ready ? (eight ? w8 : w16) : q5 offset:0 atIndex:1];
                    [e setBuffer:eight ? x8 : x32 offset:0 atIndex:2]; [e setBuffer:dst offset:0 atIndex:3];
                    [e setBuffer:ws offset:0 atIndex:4]; [e setBuffer:xs offset:0 atIndex:5];
                    if (!ready) [e setThreadgroupMemoryLength:64*64*2 atIndex:0];
                    [e dispatchThreadgroups:MTLSizeMake(a.N/128, a.M/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
                if (r >= 0) times[k].push_back(1000*(cb.GPUEndTime - cb.GPUStartTime));
                if (r == -1 && k < names.count) outs[k].assign((float *)dst.contents, (float *)dst.contents + size_t(a.M)*a.N);
            }
        }
        for (NSUInteger k = 0; k <= names.count; ++k) {
            std::sort(times[k].begin(), times[k].end());
            const double ms = times[k][times[k].size()/2];
            double err = 0, ref = 0;
            if (k < names.count) for (size_t i = 0; i < outs[k].size(); ++i) { const double d = outs[k][i] - outs[2][i]; err += d*d; ref += double(outs[2][i])*outs[2][i]; }
            printf("{\"K\":%d,\"M\":%d,\"N\":%d,\"kernel\":\"%s\",\"ms\":%.4f,\"tmacs\":%.1f,\"relative_rms\":%.5f}\n", a.K, a.M, a.N,
                k == names.count ? "round_inputs" : [names[k] UTF8String], ms, k == names.count ? 0. : double(cells)*a.N/ms/1e9, ref ? std::sqrt(err/ref) : 0.);
        }
        fflush(stdout);
    }
} }
