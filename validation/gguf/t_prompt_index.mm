// Model-free screen: sparse index scores for 2,048 tokens. score = sum over heads of max(q.k, 0)*w + mask.
// "ref" repeats the engine's kernel (half inputs, 8 x 8 SIMD-group matrices). "mm" keeps queries in FP32 and
// multiplies on the matrix hardware, one product per head, adding scores where they lie in registers.
// Errors and the chosen top 512 keys are compared with FP64 on every score.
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
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
struct Args { int keys, tokens, heads; };
kernel void ref(constant Args & a [[buffer(0)]], device const float * q [[buffer(1)]], device const float * k [[buffer(2)]],
        device const float * w [[buffer(3)]], device const half * mask [[buffer(4)]], device float * dst [[buffer(5)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort me [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short DK = 128, H8 = 8, P = 8, NSG = 8, NK = P*NSG, NT = 32*NSG;
    const int key0 = tg.x*NK;
    threadgroup half sk[NK*DK];
    for (short i = me; i < NK*DK/16; i += NT) {
        half4x4 t;
        const int key = key0 + i/8;
        if (key < a.keys) t = half4x4(((device const float4x4 *)(k + key*DK))[i%8]); else FOR_UNROLL (short j = 0; j < 4; ++j) t[j] = 0;
        ((threadgroup half4x4 *)sk)[i] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 mk[DK/8];
    FOR_UNROLL (short i = 0; i < DK/8; ++i) simdgroup_load(mk[i], sk + sg*P*DK + 8*i, DK, 0, true);
    threadgroup half4 sq4[H8*DK/4];
    threadgroup half * sq = (threadgroup half *)sq4;
    threadgroup float sw[H8], sqk[NSG*H8*P];
    for (short b = 0; b < 8; ++b) {
        const int token = tg.y*8 + b;
        float score = 0;
        for (short i = me; i < H8*DK/4; i += NT) {
            const short h = i/(DK/4);
            sq4[i] = h < a.heads ? half4(((device const float4 *)(q + (token*a.heads + h)*DK))[i%(DK/4)]) : half4(0);
        }
        if (me < H8) sw[me] = me < a.heads ? w[token*a.heads + me] : 0.f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 m = make_filled_simdgroup_matrix<float, 8>(0.f);
        FOR_UNROLL (short i = 0; i < DK/8; ++i) { simdgroup_half8x8 mq; simdgroup_load(mq, sq + 8*i, DK, 0, false); simdgroup_multiply_accumulate(m, mq, mk[i], m); }
        threadgroup float * p = sqk + sg*H8*P;
        simdgroup_store(m, p, P, 0, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < P) FOR_UNROLL (short h = 0; h < H8; ++h) score += max(p[h*P + lane], 0.f)*sw[h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int key = key0 + sg*P + lane;
        if (lane < P && key < a.keys) dst[ulong(token)*a.keys + key] = score + float(mask[ulong(token)*a.keys + key]);
    }
}
kernel void narrow(constant Args & a [[buffer(0)]], device const float4 * k [[buffer(2)]], device half4 * out [[buffer(6)]], uint i [[thread_position_in_grid]]) { out[i] = half4(k[i]); }
kernel void narrowq(constant Args & a [[buffer(0)]], device const float4 * q [[buffer(1)]], device half4 * out [[buffer(7)]], uint i [[thread_position_in_grid]]) { out[i] = half4(q[i]); }
template<int T, int P, int S, typename Q>
kernel void mm(constant Args & a [[buffer(0)]], device Q * q [[buffer(8)]], device half * k [[buffer(6)]],
        device const float * w [[buffer(3)]], device const half * mask [[buffer(4)]], device float * dst [[buffer(5)]],
        uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int D = 128;
    const int key0 = tg.x*P, t0 = tg.y*T, keys = min(P, a.keys - key0), tokens = min(T, a.tokens - t0);
    matmul2d<matmul2d_descriptor(T, P, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<S>> op;
    auto tk = tensor(k + key0*D, dextents<int, 2>(D, keys));
    q += ulong(t0)*a.heads*D;
    auto shape = tensor(q, dextents<int, 2>(D, tokens), array<int, 2>({1, a.heads*D}));
    auto dot = op.template get_destination_cooperative_tensor<decltype(shape), decltype(tk), float>();
    auto sum = op.template get_destination_cooperative_tensor<decltype(shape), decltype(tk), float>();
    FOR_UNROLL (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] = 0;
    for (int h = 0; h < a.heads; ++h) {
        auto tq = tensor(q + h*D, dextents<int, 2>(D, tokens), array<int, 2>({1, a.heads*D}));
        op.run(tq, tk, dot);
        FOR_UNROLL (ushort i = 0; i < dot.get_capacity(); ++i) if (dot.is_valid_element(i)) {
            auto p = dot.get_multidimensional_index(i);
            if (int(p[1]) < tokens) sum[i] += max(dot[i], 0.f)*w[(t0 + p[1])*a.heads + h];
        }
    }
    FOR_UNROLL (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) {
        auto p = sum.get_multidimensional_index(i);
        if (int(p[0]) < keys && int(p[1]) < tokens) { const ulong at = ulong(t0 + p[1])*a.keys + key0 + p[0]; dst[at] = sum[i] + float(mask[at]); }
    }
}
#define V(T, P, S) template [[host_name("mm_" #T "_" #P "_" #S "_0")]] kernel decltype(mm<T, P, S, float>) mm<T, P, S, float>; template [[host_name("mm_" #T "_" #P "_" #S "_1")]] kernel decltype(mm<T, P, S, half>) mm<T, P, S, half>;
@LIST@
)METAL";
struct Args { int keys, tokens, heads; };
int main(int argc, char ** argv) { @autoreleasepool {
    const int K = atoi(argv[1]), N = 2048, H = 4, D = 128, L = 4;
    std::string list; std::vector<std::array<int, 4>> kinds{{8, 64, 8, 0}};
    for (int i = 2; i < argc; ++i) { std::array<int, 4> v; if (sscanf(argv[i], "%d,%d,%d,%d", &v[0], &v[1], &v[2], &v[3]) != 4) return 2; kinds.push_back(v); char b[80]; snprintf(b, 80, "V(%d, %d, %d)\n", v[0], v[1], v[2]); if (list.find(b) == std::string::npos) list += b; }
    std::string src = SOURCE; src.replace(src.find("@LIST@"), 6, list);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); NSError * error = nil;
    MTLCompileOptions * options = [MTLCompileOptions new]; options.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:options error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](NSString * n) { auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&error]; if (!p) { fprintf(stderr, "%s\n", n.UTF8String); exit(1); } return p; };
    std::vector<id<MTLComputePipelineState>> ps;
    for (size_t g = 0; g < kinds.size(); ++g) ps.push_back(pipe(g ? [NSString stringWithFormat:@"mm_%d_%d_%d_%d", kinds[g][0], kinds[g][1], kinds[g][2], kinds[g][3]] : @"ref"));
    id<MTLComputePipelineState> narrow = pipe(@"narrow"), narrowq = pipe(@"narrowq");
    auto buf = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    NSMutableArray<id<MTLBuffer>> * q = [NSMutableArray new], * k = [NSMutableArray new], * o = [NSMutableArray new];
    id<MTLBuffer> w = buf(N*H*4), m = buf(size_t(N)*K*2), scratch = buf(size_t(K)*D*2), qs = buf(size_t(N)*H*D*2);
    std::mt19937 rng(3); std::normal_distribution<float> normal;
    for (int i = 0; i < N*H; ++i) ((float *)w.contents)[i] = 1/std::sqrt(128.f);
    for (int t = 0; t < N; ++t) for (int i = 0; i < K; ++i) ((uint16_t *)m.contents)[size_t(t)*K + i] = i < K - N/4 + t/4 ? 0 : 0xfc00;
    // Unit-RMS rows with a shared direction, as after an RMS norm.
    auto fill = [&](float * x, size_t rows) { std::vector<float> base(D); std::mt19937 r2(5); for (auto & b : base) b = normal(r2); for (size_t r = 0; r < rows; ++r) { double s = 0; float * p = x + r*D; for (int i = 0; i < D; ++i) { p[i] = 0.4f*base[i] + normal(rng); s += p[i]*p[i]; } for (int i = 0; i < D; ++i) p[i] /= std::sqrt(s/D); } };
    for (int l = 0; l < L; ++l) { [q addObject:buf(size_t(N)*H*D*4)]; [k addObject:buf(size_t(K)*D*4)]; [o addObject:buf(size_t(N)*K*4)]; fill((float *)q[l].contents, N*H); fill((float *)k[l].contents, K); }
    std::vector<double> want(size_t(N)*K); double * put = want.data(); id<MTLBuffer> q0 = q[0], k0 = k[0];
    dispatch_apply(N, DISPATCH_APPLY_AUTO, ^(size_t t) {
        const float * x = (float *)q0.contents, * y = (float *)k0.contents;
        for (int i = 0; i < K; ++i) { double s = 0; for (int h = 0; h < H; ++h) { double d = 0; for (int j = 0; j < D; ++j) d += double(x[(t*H + h)*D + j])*y[size_t(i)*D + j]; s += std::max(d, 0.)/std::sqrt(128.); }
            put[t*K + i] = ((uint16_t *)m.contents)[t*K + i] ? -INFINITY : s; }
    });
    const int top = std::min(512, K);
    auto picked = [&](auto * s) { std::vector<int> at(K); for (int i = 0; i < K; ++i) at[i] = i; std::nth_element(at.begin(), at.begin() + top - 1, at.end(), [&](int x, int y) { return s[x] > s[y] || (s[x] == s[y] && x < y); }); at.resize(top); std::sort(at.begin(), at.end()); return at; };
    std::vector<std::vector<int>> right(N); for (int t = 0; t < N; ++t) right[t] = picked(&want[size_t(t)*K]);
    std::vector<std::vector<double>> times(kinds.size()); id<MTLCommandQueue> queue = [dev newCommandQueue]; Args a{K, N, H};
    std::vector<std::string> notes; std::vector<float> first;
    for (int round = -1; round < 7; ++round) for (size_t j = 0; j < kinds.size(); ++j) {
        const size_t g = round < 0 ? j : (j + round)%kinds.size(); auto & v = kinds[g];
        id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (int l = 0; l < L; ++l) {
            if (round < 0) memset(o[l].contents, 0x7f, o[l].length);
            [e setBytes:&a length:sizeof a atIndex:0]; [e setBuffer:q[l] offset:0 atIndex:1]; [e setBuffer:k[l] offset:0 atIndex:2]; [e setBuffer:w offset:0 atIndex:3];
            [e setBuffer:m offset:0 atIndex:4]; [e setBuffer:o[l] offset:0 atIndex:5]; [e setBuffer:scratch offset:0 atIndex:6];
            [e setBuffer:(v[3] ? qs : q[l]) offset:0 atIndex:8];
            if (v[3]) { [e setBuffer:qs offset:0 atIndex:7]; [e setComputePipelineState:narrowq]; [e dispatchThreads:MTLSizeMake(size_t(N)*H*D/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }
            if (g) { [e setComputePipelineState:narrow]; [e dispatchThreads:MTLSizeMake(size_t(K)*D/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }
            [e setComputePipelineState:ps[g]];
            [e dispatchThreadgroups:MTLSizeMake((K + v[1] - 1)/v[1], (N + v[0] - 1)/v[0], 1) threadsPerThreadgroup:MTLSizeMake(32*v[2], 1, 1)];
        }
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
        if (round >= 0) { times[g].push_back(1000*(cb.GPUEndTime - cb.GPUStartTime)/L); continue; }
        const float * y = (float *)o[0].contents; double err = 0, all = 0, worst = 0; long swapped = 0, rows = 0, bad = 0;
        for (size_t i = 0; i < want.size(); ++i) { if (std::isinf(want[i])) { bad += y[i] != -INFINITY; continue; } if (!std::isfinite(y[i])) { ++bad; continue; } const double d = y[i] - want[i]; err += d*d; all += want[i]*want[i]; worst = std::max(worst, std::fabs(d)); }
        for (int t = 0; t < N; ++t) { auto p = picked(y + size_t(t)*K); std::vector<int> d; std::set_difference(p.begin(), p.end(), right[t].begin(), right[t].end(), std::back_inserter(d)); swapped += d.size(); rows += !d.empty(); }
        if (!g) first.assign(y, y + want.size()); long unlike = 0, sets = 0; for (size_t i = 0; i < want.size(); ++i) unlike += memcmp(y + i, &first[i], 4) != 0;
        for (int t = 0; t < N; ++t) sets += picked(y + size_t(t)*K) != picked(&first[size_t(t)*K]);
        char b[320]; snprintf(b, 320, "bits unlike ref %ld of %zu, top-512 sets unlike ref %ld  relative %.2g worst %.2g  wrong infinities %ld  top-512 members not in FP64's: %ld of %ld, in %ld tokens", unlike, want.size(), sets, std::sqrt(err/all), worst, bad, swapped, long(N)*top, rows); notes.push_back(b);
    }
    for (size_t g = 0; g < kinds.size(); ++g) { auto & t = times[g]; std::sort(t.begin(), t.end()); printf("keys %d %s %d,%d,%d half queries %d  %.3f ms (min %.3f)  %s\n", K, g ? "mm " : "ref", kinds[g][0], kinds[g][1], kinds[g][2], kinds[g][3], t[t.size()/2], t[0], notes[g].c_str()); }
} }
