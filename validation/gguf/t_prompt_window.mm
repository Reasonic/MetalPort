// Model-free screen: window attention that walks the cache in blocks shared by all windows.
// GENERATED once from build_window_attention.py: kernels "whole" are the shipped ones. "phased" stops after each
// block of keys and keeps its sums in device memory, so all windows read the same few megabytes at the same time.
// args per section: KEYS then W,PHASES ...  (PHASES 0 = shipped kernel)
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

// Optional sparse attention for windows of neighbouring queries.
struct mp_window_args {
    int keys, queries, heads, kvheads, window, stride;   // stride: list entries per window
    int row, kvhead, mask;                               // distances in half values
    float scale;
    ulong nb01, nb02;
};
constant int MP_WINDOW_D = 256; // head size
constant int MP_WINDOW_G = 8;   // heads that share keys
constant int MP_WINDOW_C = 32;  // keys per tile
constant int MP_WINDOW_S = 8;   // SIMD groups per threadgroup

// Scale the queries once and order them as [kv head][query][head][D].
kernel void kernel_mp_window_queries(constant mp_window_args & a [[buffer(0)]], device const char * q [[buffer(1)]],
        device half4 * out [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
    device const float4 * row = (device const float4 *)(q + at.y*a.nb02 + at.z*a.nb01);
    const uint slot = (at.y/MP_WINDOW_G*a.queries + at.z)*MP_WINDOW_G + at.y%MP_WINDOW_G;
    out[slot*(MP_WINDOW_D/4) + at.x] = half4(row[at.x]*a.scale);
}

// List every cache row that some query in the window selected, in order.
kernel void kernel_mp_window_rows(constant mp_window_args & a [[buffer(0)]], device const ushort * mask [[buffer(1)]],
        device int * list [[buffer(2)]], uint w [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device int * out = list + w*a.stride;
    int count = 0;
    for (int at = 0; at < a.keys; at += 128) {
        bool4 any = false;
        const int col = at + 4*lane;
        for (int n = 0; n < a.window; ++n) {
            device const ushort * bits = mask + ulong(w*a.window + n)*a.mask + col;
            for (int j = 0; j < 4; ++j) if (col + j < a.keys) any[j] |= (bits[j] & 0x7c00) != 0x7c00;
        }
        const int4 on = int4(any);
        const int mine = on.x + on.y + on.z + on.w;
        int pos = count + simd_prefix_exclusive_sum(mine);
        for (int j = 0; j < 4; ++j) if (any[j]) { if (pos < a.stride) out[pos] = col + j; ++pos; }
        count += simd_sum(mine);
    }
    // Fill the last tile, then mark the start of the next one: readers stop at a tile that begins with -1.
    const int end = min((count + MP_WINDOW_C - 1)/MP_WINDOW_C*MP_WINDOW_C + 1, a.stride);
    for (int i = count + lane; i < end; i += 32) out[i] = -1;
}

template<int W>
kernel void kernel_mp_window_attention(constant mp_window_args & a [[buffer(0)]], device half * q [[buffer(1)]],
        device const half * k [[buffer(2)]], device const half * v [[buffer(3)]], device const half * mask [[buffer(4)]],
        device const int * list [[buffer(5)]], device float * dst [[buffer(6)]], threadgroup float * scores [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort me [[thread_index_in_threadgroup]]) {
    constexpr int D = MP_WINDOW_D, G = MP_WINDOW_G, C = MP_WINDOW_C, NSG = MP_WINDOW_S, R = W*G, NR = R/NSG;
    // scores: [R, C], filled only when a maximum has to move
    threadgroup float * top = scores + R*C;                          // [R] running maximum
    threadgroup float * gain = top + R;                              // [R] rescale of earlier sums
    threadgroup int * moved = (threadgroup int *)(gain + R);         // tile whose maximum moved
    threadgroup half * bias = (threadgroup half *)(moved + 4);       // [W, C] mask of this tile
    threadgroup half * probs = bias + W*C;                           // [R, C]
    threadgroup half * rows = probs + R*C;                           // [C, D] gathered keys, then values
    const int first = tg.x*W;
    q += (tg.y*a.queries + first)*G*D;
    k += tg.y*a.kvhead;
    v += tg.y*a.kvhead;
    list += tg.x*a.stride;
    auto tq = tensor(q, dextents<int, 2>(D, R));
    auto tp = tensor(probs, dextents<int, 2>(C, R));
    auto tr = tensor(rows, dextents<int, 2>(D, C));
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    matmul2d<matmul2d_descriptor(R, C, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<NSG>> score;
    matmul2d<matmul2d_descriptor(R, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> blend;
    auto dots = score.template get_destination_cooperative_tensor<decltype(tq), decltype(tr), float>();
    auto sum = blend.template get_destination_cooperative_tensor<decltype(tp), decltype(tr), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] = 0;
    float total[NR];
    for (int j = 0; j < NR; ++j) total[j] = 0;
    for (int i = me; i < R; i += NSG*32) top[i] = -FLT_MAX/2;
    if (me == 0) moved[0] = -1;
    const auto live = [](half b) { return (as_type<ushort>(b) & 0x7c00) != 0x7c00; };
    const auto gather = [&](device const half * from, int at) {
        for (int i = me; i < C*D/4; i += NSG*32) {
            const int row = list[at + i/(D/4)];
            ((threadgroup half4 *)rows)[i] = row < 0 ? half4(0) : ((device const half4 *)(from + ulong(row)*a.row))[i%(D/4)];
        }
    };
    for (int at = 0; at < a.stride && list[at] >= 0; at += C) {
        gather(k, at);
        for (int i = me; i < W*C; i += NSG*32) {
            const int row = list[at + i%C];
            bias[i] = row < 0 ? -HUGE_VALH : mask[ulong(first + i/C)*a.mask + row];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        score.run(tq, tr, dots);
        // Each lane turns the scores it holds into weights against the last known maximum.
        bool over = false;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
            auto p = dots.get_multidimensional_index(i);
            const half b = bias[p[1]/G*C + p[0]];
            const float x = dots[i] + float(b) - top[p[1]];
            over |= live(b) && x > 8;
            probs[p[1]*C + p[0]] = live(b) ? half(exp(min(x, 8.f))) : 0.h;
        }
        if (over) moved[0] = at;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (moved[0] == at) {
            // Rare: some maximum grew by more than 8. Move it, redo this tile and rescale the sums.
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
                auto p = dots.get_multidimensional_index(i);
                const half b = bias[p[1]/G*C + p[0]];
                scores[p[1]*C + p[0]] = live(b) ? dots[i] + float(b) : -FLT_MAX;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < NR; ++j) {
                const int r = j*NSG + sg;
                const float x = scores[r*C + lane], m = simd_max(x), old = simd_broadcast_first(top[r]);
                const float next = m > old + 8 ? m : old, g = next == old ? 1.f : exp(old - next);
                total[j] *= g;
                probs[r*C + lane] = x == -FLT_MAX ? 0.h : half(exp(x - next));
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0) { top[r] = next; gain[r] = g; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] *= gain[sum.get_multidimensional_index(i)[1]];
        }
        gather(v, at);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        blend.run(tp, tr, sum);
        for (int j = 0; j < NR; ++j) total[j] += simd_sum(float(probs[(j*NSG + sg)*C + lane]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int j = 0; j < NR; ++j) if (lane == 0) gain[j*NSG + sg] = total[j] == 0 ? 0 : 1/total[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) {
        auto p = sum.get_multidimensional_index(i);
        dst[(ulong(first + p[1]/G)*a.heads + tg.y*G + p[1]%G)*D + p[0]] = sum[i]*gain[p[1]];
    }
}
typedef decltype(kernel_mp_window_attention<4>) mp_window_attention_t;
template [[host_name("kernel_mp_window_attention_2")]] kernel mp_window_attention_t kernel_mp_window_attention<2>;
template [[host_name("kernel_mp_window_attention_4")]] kernel mp_window_attention_t kernel_mp_window_attention<4>;
template [[host_name("kernel_mp_window_attention_8")]] kernel mp_window_attention_t kernel_mp_window_attention<8>;
kernel void phased_rows(constant mp_window_args & a [[buffer(0)]], device const ushort * mask [[buffer(1)]],
        device int * list [[buffer(2)]], constant int2 & part [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint w = tg.x;
    device int * out = list + (w*part.y + tg.y)*a.stride;
    const int span = (a.keys/part.y + 127)/128*128, from = tg.y*span, to = min(a.keys, from + span);
    int count = 0;
    for (int at = from; at < to; at += 128) {
        bool4 any = false;
        const int col = at + 4*lane;
        for (int n = 0; n < a.window; ++n) {
            device const ushort * bits = mask + ulong(w*a.window + n)*a.mask + col;
            for (int j = 0; j < 4; ++j) if (col + j < a.keys) any[j] |= (bits[j] & 0x7c00) != 0x7c00;
        }
        const int4 on = int4(any);
        const int mine = on.x + on.y + on.z + on.w;
        int pos = count + simd_prefix_exclusive_sum(mine);
        for (int j = 0; j < 4; ++j) if (any[j]) { if (pos < a.stride) out[pos] = col + j; ++pos; }
        count += simd_sum(mine);
    }
    // Fill the last tile, then mark the start of the next one: readers stop at a tile that begins with -1.
    const int end = min((count + MP_WINDOW_C - 1)/MP_WINDOW_C*MP_WINDOW_C + 1, a.stride);
    for (int i = count + lane; i < end; i += 32) out[i] = -1;
}

template<int W>
kernel void phased(constant mp_window_args & a [[buffer(0)]], device half * q [[buffer(1)]],
        device const half * k [[buffer(2)]], device const half * v [[buffer(3)]], device const half * mask [[buffer(4)]],
        device const int * list [[buffer(5)]], device float * dst [[buffer(6)]], constant int2 & part [[buffer(7)]], device float * state [[buffer(8)]], threadgroup float * scores [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort me [[thread_index_in_threadgroup]]) {
    constexpr int D = MP_WINDOW_D, G = MP_WINDOW_G, C = MP_WINDOW_C, NSG = MP_WINDOW_S, R = W*G, NR = R/NSG;
    // scores: [R, C], filled only when a maximum has to move
    threadgroup float * top = scores + R*C;                          // [R] running maximum
    threadgroup float * gain = top + R;                              // [R] rescale of earlier sums
    threadgroup int * moved = (threadgroup int *)(gain + R);         // tile whose maximum moved
    threadgroup half * bias = (threadgroup half *)(moved + 4);       // [W, C] mask of this tile
    threadgroup half * probs = bias + W*C;                           // [R, C]
    threadgroup half * rows = probs + R*C;                           // [C, D] gathered keys, then values
    const int first = tg.x*W;
    q += (tg.y*a.queries + first)*G*D;
    k += tg.y*a.kvhead;
    v += tg.y*a.kvhead;
    list += (tg.x*part.y + part.x)*a.stride;
    state += (tg.y*(a.queries/W) + tg.x)*R*(D + 2);
    const bool begin = part.x == 0, end = part.x == part.y - 1;
    auto tq = tensor(q, dextents<int, 2>(D, R));
    auto tp = tensor(probs, dextents<int, 2>(C, R));
    auto tr = tensor(rows, dextents<int, 2>(D, C));
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    matmul2d<matmul2d_descriptor(R, C, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<NSG>> score;
    matmul2d<matmul2d_descriptor(R, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> blend;
    auto dots = score.template get_destination_cooperative_tensor<decltype(tq), decltype(tr), float>();
    auto sum = blend.template get_destination_cooperative_tensor<decltype(tp), decltype(tr), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) { auto p = sum.get_multidimensional_index(i); sum[i] = begin ? 0.f : state[p[1]*D + p[0]]; }
    float total[NR];
    for (int j = 0; j < NR; ++j) total[j] = begin ? 0.f : state[R*D + j*NSG + sg];
    for (int i = me; i < R; i += NSG*32) top[i] = begin ? -FLT_MAX/2 : state[R*D + R + i];
    if (me == 0) moved[0] = -1;
    const auto live = [](half b) { return (as_type<ushort>(b) & 0x7c00) != 0x7c00; };
    const auto gather = [&](device const half * from, int at) {
        for (int i = me; i < C*D/4; i += NSG*32) {
            const int row = list[at + i/(D/4)];
            ((threadgroup half4 *)rows)[i] = row < 0 ? half4(0) : ((device const half4 *)(from + ulong(row)*a.row))[i%(D/4)];
        }
    };
    for (int at = 0; at < a.stride && list[at] >= 0; at += C) {
        gather(k, at);
        for (int i = me; i < W*C; i += NSG*32) {
            const int row = list[at + i%C];
            bias[i] = row < 0 ? -HUGE_VALH : mask[ulong(first + i/C)*a.mask + row];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        score.run(tq, tr, dots);
        // Each lane turns the scores it holds into weights against the last known maximum.
        bool over = false;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
            auto p = dots.get_multidimensional_index(i);
            const half b = bias[p[1]/G*C + p[0]];
            const float x = dots[i] + float(b) - top[p[1]];
            over |= live(b) && x > 8;
            probs[p[1]*C + p[0]] = live(b) ? half(exp(min(x, 8.f))) : 0.h;
        }
        if (over) moved[0] = at;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (moved[0] == at) {
            // Rare: some maximum grew by more than 8. Move it, redo this tile and rescale the sums.
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
                auto p = dots.get_multidimensional_index(i);
                const half b = bias[p[1]/G*C + p[0]];
                scores[p[1]*C + p[0]] = live(b) ? dots[i] + float(b) : -FLT_MAX;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < NR; ++j) {
                const int r = j*NSG + sg;
                const float x = scores[r*C + lane], m = simd_max(x), old = simd_broadcast_first(top[r]);
                const float next = m > old + 8 ? m : old, g = next == old ? 1.f : exp(old - next);
                total[j] *= g;
                probs[r*C + lane] = x == -FLT_MAX ? 0.h : half(exp(x - next));
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0) { top[r] = next; gain[r] = g; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] *= gain[sum.get_multidimensional_index(i)[1]];
        }
        gather(v, at);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        blend.run(tp, tr, sum);
        for (int j = 0; j < NR; ++j) total[j] += simd_sum(float(probs[(j*NSG + sg)*C + lane]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!end) {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) { auto p = sum.get_multidimensional_index(i); state[p[1]*D + p[0]] = sum[i]; }
        for (int j = 0; j < NR; ++j) if (lane == 0) { const int r = j*NSG + sg; state[R*D + r] = total[j]; state[R*D + R + r] = top[r]; }
        return;
    }
    for (int j = 0; j < NR; ++j) if (lane == 0) gain[j*NSG + sg] = total[j] == 0 ? 0 : 1/total[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) {
        auto p = sum.get_multidimensional_index(i);
        dst[(ulong(first + p[1]/G)*a.heads + tg.y*G + p[1]%G)*D + p[0]] = sum[i]*gain[p[1]];
    }
}
template [[host_name("phased_4")]] kernel decltype(phased<4>) phased<4>;
template [[host_name("phased_8")]] kernel decltype(phased<8>) phased<8>;
)METAL";
struct Args { int keys, queries, heads, kvheads, window, stride, row, kvhead, mask; float scale; uint64_t nb01, nb02; };
int main(int argc, char ** argv) { @autoreleasepool {
    const int K = atoi(argv[1]), N = 2048, H = 16, KV = 2, D = 256, L = 2, PICK = 512;
    std::vector<std::pair<int, int>> kinds{{4, 0}};
    for (int i = 2; i < argc; ++i) { int w, p; if (sscanf(argv[i], "%d,%d", &w, &p) != 2) return 2; kinds.push_back({w, p}); }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); NSError * error = nil;
    MTLCompileOptions * options = [MTLCompileOptions new]; options.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SOURCE) options:options error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](NSString * n) { auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&error]; if (!p) { fprintf(stderr, "%s\n", n.UTF8String); exit(1); } return p; };
    id<MTLComputePipelineState> load = pipe(@"kernel_mp_window_queries"), rows = pipe(@"kernel_mp_window_rows"), rowsp = pipe(@"phased_rows");
    auto buf = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(5); std::normal_distribution<float> normal;
    std::vector<float> pool(1 << 20); for (auto & v : pool) v = normal(rng);
    id<MTLBuffer> q = buf(size_t(N)*H*D*4), mask = buf(size_t(N)*K*2), halves = buf(size_t(N)*H*D*2), state = buf(size_t(N/4)*KV*64*(D + 2)*4);
    id<MTLBuffer> k[L], v[L], o[L];
    for (size_t i = 0; i < size_t(N)*H*D; ++i) ((float *)q.contents)[i] = pool[(i*7 + i/977) & 0xfffff];
    for (int l = 0; l < L; ++l) { k[l] = buf(size_t(K)*KV*D*2); v[l] = buf(size_t(K)*KV*D*2); o[l] = buf(size_t(N)*H*D*4);
        for (size_t i = 0; i < size_t(K)*KV*D; ++i) { ((__fp16 *)k[l].contents)[i] = pool[(i*3 + i/1013 + l) & 0xfffff]; ((__fp16 *)v[l].contents)[i] = pool[(i*5 + i/1019 + l) & 0xfffff]; } }
    // Every token picks 512 blocks of four rows. Four neighbours share 323 of them, which matches the measured 1.9 times fewer rows.
    __fp16 * m = (__fp16 *)mask.contents; for (size_t i = 0; i < size_t(N)*K; ++i) m[i] = -INFINITY;
    const int blocks = K/4, common = std::min(blocks, 323); std::vector<int> all(blocks); for (int i = 0; i < blocks; ++i) all[i] = i;
    for (int t = 0; t < N; ++t) {
        static std::vector<int> shared; if (t % 4 == 0) { std::shuffle(all.begin(), all.end(), rng); shared.assign(all.begin(), all.begin() + common); }
        std::vector<char> on(blocks); int n = 0; for (int b : shared) { on[b] = 1; ++n; }
        while (n < std::min(PICK, blocks)) { const int b = rng() % blocks; if (!on[b]) { on[b] = 1; ++n; } }
        for (int b = 0; b < blocks; ++b) if (on[b]) for (int j = 0; j < 4; ++j) m[size_t(t)*K + 4*b + j] = 0;
    }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    std::vector<std::vector<double>> times(kinds.size()); std::vector<double> diff(kinds.size()); std::vector<float> ref;
    id<MTLBuffer> list = buf(size_t(N/4)*(K + 32*256)*4);
    for (int round = -1; round < 5; ++round) for (size_t j = 0; j < kinds.size(); ++j) {
        const size_t g = round < 0 ? j : (j + round)%kinds.size(); const int W = kinds[g].first, P = kinds[g].second, parts = std::max(P, 1);
        const int span = P ? (K/P + 127)/128*128 : K, stride = std::min((span + 31)/32*32 + (P ? 32 : 0), P ? 1 << 30 : W*2080);
        Args a{K, N, H, KV, W, stride, D, K*D, K, 1.f/16, uint64_t(H)*D*4, uint64_t(D)*4};
        id<MTLComputePipelineState> run = pipe([NSString stringWithFormat:P ? @"phased_%d" : @"kernel_mp_window_attention_%d", W]);
        id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (int l = 0; l < L; ++l) {
            if (round < 0) memset(o[l].contents, 0x7f, o[l].length);
            [e setBytes:&a length:sizeof a atIndex:0]; [e setBuffer:q offset:0 atIndex:1]; [e setBuffer:halves offset:0 atIndex:2];
            [e setComputePipelineState:load]; [e dispatchThreadgroups:MTLSizeMake(1, H/8, N) threadsPerThreadgroup:MTLSizeMake(64, 8, 1)];
            int part[2] = {0, parts}; [e setBytes:part length:8 atIndex:7]; [e setBuffer:mask offset:0 atIndex:1]; [e setBuffer:list offset:0 atIndex:2];
            [e setComputePipelineState:P ? rowsp : rows]; [e dispatchThreadgroups:MTLSizeMake(N/W, parts, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e setComputePipelineState:run]; [e setBuffer:halves offset:0 atIndex:1]; [e setBuffer:k[l] offset:0 atIndex:2]; [e setBuffer:v[l] offset:0 atIndex:3];
            [e setBuffer:mask offset:0 atIndex:4]; [e setBuffer:list offset:0 atIndex:5]; [e setBuffer:o[l] offset:0 atIndex:6]; [e setBuffer:state offset:0 atIndex:8];
            const int R = W*8; [e setThreadgroupMemoryLength:(R*32*6 + R*8 + 16 + W*64 + 16384 + 15)/16*16 atIndex:0];
            for (int p = 0; p < parts; ++p) { part[0] = p; [e setBytes:part length:8 atIndex:7]; [e dispatchThreadgroups:MTLSizeMake(N/W, KV, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }
        }
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
        if (round >= 0) { times[g].push_back(1000*(cb.GPUEndTime - cb.GPUStartTime)/L); continue; }
        const float * y = (float *)o[L-1].contents; const size_t n = size_t(N)*H*D; if (!g) ref.assign(y, y + n);
        double e2 = 0, s2 = 0; for (size_t i = 0; i < n; ++i) { const double d = y[i] - ref[i]; e2 += d*d; s2 += double(ref[i])*ref[i]; } diff[g] = std::sqrt(e2/s2);
    }
    for (size_t g = 0; g < kinds.size(); ++g) { auto & t = times[g]; std::sort(t.begin(), t.end()); printf("keys %d window %d blocks %d  %.3f ms (min %.3f)  relative to shipped %.2g\n", K, kinds[g].first, kinds[g].second, t[t.size()/2], t[0], diff[g]); }
} }
