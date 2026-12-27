// Model-free speed screen: sparse attention for a window of neighbouring queries on tensor hardware.
// All heads that share keys, for W consecutive queries, form one matrix. Its keys are the union of
// the rows those queries selected, gathered into register tensors.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static const char * SOURCE = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct Args { int keys, queries, heads, kvheads, window, stride; float scale; };
constant int D = 256;

kernel void load_queries(constant Args & a [[buffer(0)]], device const float4 * q [[buffer(1)]], device half4 * out [[buffer(2)]],
        uint2 at [[thread_position_in_grid]]) {
    // [query][head][D] -> [kv head][query][head in group][D]
    const uint h = at.y%a.heads, n = at.y/a.heads, g = a.heads/a.kvheads;
    out[(((h/g)*a.queries + n)*g + h%g)*(D/4) + at.x] = half4(q[at.y*(D/4) + at.x]*a.scale);
}

kernel void union_rows(constant Args & a [[buffer(0)]], device const ushort4 * mask [[buffer(1)]], device int * list [[buffer(2)]],
        uint w [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device int * out = list + w*a.stride;
    int count = 0;
    for (int at = 0; at < a.keys/4; at += 32) {
        bool4 any = false;
        if (at + int(lane) < a.keys/4) for (int q = 0; q < a.window; ++q) any |= mask[(w*a.window + q)*(a.keys/4) + at + lane] != ushort4(0xfc00);
        const int4 on = int4(any);
        const int mine = on.x + on.y + on.z + on.w;
        int pos = count + simd_prefix_exclusive_sum(mine);
        for (int j = 0; j < 4; ++j) if (any[j]) out[pos++] = 4*(at + lane) + j;
        count += simd_sum(mine);
    }
    const int end = min((count + 127)/128*128, a.stride);
    for (int i = count + lane; i < end; i += 32) out[i] = -1;
    if (lane == 0 && end < a.stride) out[end] = -2;
}

// One matrix operation shared by NSG SIMD groups.
template<int W, int C, int NSG, int P, int X>
kernel void shared_groups(constant Args & a [[buffer(0)]], device half * q [[buffer(1)]], device const half * k [[buffer(2)]],
        device const half * v [[buffer(3)]], device const half * mask [[buffer(4)]], device const int * list [[buffer(5)]], device float * dst [[buffer(6)]],
        threadgroup char * shmem [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int G = 8, R = W*G, NR = R/NSG, NC = (C + 31)/32, B = D/P; // P column panels per gather
    threadgroup float * ss = (threadgroup float *)shmem;
    threadgroup half * sp = (threadgroup half *)(ss + R*C);
    threadgroup float * sr = (threadgroup float *)(sp + R*C);
    threadgroup int * sf = (threadgroup int *)(sr + R);
    threadgroup half * sg16 = (threadgroup half *)(sf + 4);
    q += (tg.y*a.queries + tg.x*W)*G*D;
    k += tg.y*D; v += tg.y*D;
    list += tg.x*a.stride;
    const int step = a.kvheads*D;
    auto ts = tensor(ss, dextents<int, 2>(C, R));
    auto tp = tensor(sp, dextents<int, 2>(C, R));
    auto tr = tensor(sg16, dextents<int, 2>(B, C));
    using mpp::tensor_ops::matmul2d; using mpp::tensor_ops::matmul2d_descriptor;
    matmul2d<matmul2d_descriptor(R, C, B, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> qk;
    matmul2d<matmul2d_descriptor(R, B, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> pv;
    auto co0 = pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tr), float>();
    auto co1 = pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tr), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < co0.get_capacity(); ++i) if (co0.is_valid_element(i)) { co0[i] = 0; if (P > 1) co1[i] = 0; }
    float M[NR], S[NR];
    for (int j = 0; j < NR; ++j) { M[j] = -FLT_MAX/2; S[j] = 0; }
    if (lane == 0 && sg == 0) sf[0] = 0;
    const ushort me = sg*32 + lane;
    for (int at = 0, turn = 1; at < a.stride; at += C, ++turn) {
        if (list[at] < 0) break;
        auto cs = qk.template get_destination_cooperative_tensor<decltype(tr), decltype(tr), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cs.get_capacity(); ++i) if (cs.is_valid_element(i)) cs[i] = 0;
        #pragma clang loop unroll(full)
        for (int b = 0; b < P; ++b) {
            if (X != 1) for (int i = me; i < C*B/4; i += NSG*32) {
                const int row = list[at + i/(B/4)];
                ((threadgroup half4 *)sg16)[i] = row < 0 ? half4(0) : ((device const half4 *)(k + row*step + b*B))[i%(B/4)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tq = tensor(q + b*B, dextents<int, 2>(B, R), array<int, 2>({1, D}));
            if (X != 2 && X != 5) qk.run(tq, tr, cs);
            if (P > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cs.store(ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int rows[NC];
        #pragma clang loop unroll(full)
        for (int c = 0; c < NC; ++c) rows[c] = lane < C ? list[at + c*32 + lane] : -1;
        #pragma clang loop unroll(full)
        for (int j = 0; j < (X >= 4 ? 0 : NR); ++j) {
            const int r = j*NSG + sg;
            device const half * bias = mask + (tg.x*W + r/G)*a.keys;
            float s[NC], m = M[j];
            #pragma clang loop unroll(full)
            for (int c = 0; c < NC; ++c) {
                const half b = rows[c] < 0 ? -HUGE_VALH : bias[rows[c]];
                s[c] = b == -HUGE_VALH ? -FLT_MAX : ss[r*C + c*32 + lane%C] + float(b);
                m = max(m, s[c]);
            }
            m = simd_max(m);
            float ms = 1;
            if (m > M[j] + 8) { ms = exp(M[j] - m); M[j] = m; if (lane == 0) sf[0] = turn; }
            float sum = 0;
            #pragma clang loop unroll(full)
            for (int c = 0; c < NC; ++c) {
                const half p = s[c] == -FLT_MAX ? 0.h : half(exp(s[c] - M[j]));
                if (lane < C) sp[r*C + c*32 + lane] = p; sum += float(p);
            }
            S[j] = S[j]*ms + simd_sum(sum);
            if (lane == 0) sr[r] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sf[0] == turn) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < co0.get_capacity(); ++i) if (co0.is_valid_element(i)) { const float g = sr[co0.get_multidimensional_index(i)[1]]; co0[i] *= g; if (P > 1) co1[i] *= g; }
        }
        #pragma clang loop unroll(full)
        for (int b = 0; b < P; ++b) {
            if (X != 1) for (int i = me; i < C*B/4; i += NSG*32) {
                const int row = list[at + i/(B/4)];
                ((threadgroup half4 *)sg16)[i] = row < 0 ? half4(0) : ((device const half4 *)(v + row*step + b*B))[i%(B/4)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (X == 3 || X == 5) {} else if (b == 0) pv.run(tp, tr, co0); else pv.run(tp, tr, co1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (int j = 0; j < NR; ++j) if (lane == 0) sr[j*NSG + sg] = S[j] == 0 ? 0 : 1/S[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < co0.get_capacity(); ++i) if (co0.is_valid_element(i)) {
        auto p = co0.get_multidimensional_index(i);
        device float * o = dst + ((tg.x*W + p[1]/G)*a.heads + tg.y*G + p[1]%G)*D;
        o[p[0]] = co0[i]*sr[p[1]];
        if (P > 1) o[B + p[0]] = co1[i]*sr[p[1]];
    }
}

// Two overlapped stages per tile: score while loading values, then sum values while loading the next keys.
template<int W, int C, int NSG, bool TWO>
kernel void overlapped(constant Args & a [[buffer(0)]], device half * q [[buffer(1)]], device const half * k [[buffer(2)]],
        device const half * v [[buffer(3)]], device const half * mask [[buffer(4)]], device const int * list [[buffer(5)]], device float * dst [[buffer(6)]],
        threadgroup char * shmem [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int G = 8, R = W*G, NR = R/NSG;
    threadgroup half * kt = (threadgroup half *)shmem;   // [C, D] keys
    threadgroup half * vt = kt + (TWO ? C*D : 0);        // [C, D] values
    threadgroup half * sp = vt + C*D;                    // [R, C] probabilities
    threadgroup half * bias = sp + R*C;                  // [W, C] mask of this tile
    threadgroup float * top = (threadgroup float *)(bias + W*C); // [R] running maximum
    threadgroup float * gain = top + R;                  // [R] rescale
    threadgroup float * ss = gain + R;                   // [R, C] scores, only for a rescale
    threadgroup int * flag = (threadgroup int *)(ss + R*C);
    q += (tg.y*a.queries + tg.x*W)*G*D;
    k += tg.y*D; v += tg.y*D;
    list += tg.x*a.stride;
    const int step = a.kvheads*D;
    const ushort me = sg*32 + lane;
    auto tq = tensor(q, dextents<int, 2>(D, R));
    auto tk = tensor(kt, dextents<int, 2>(D, C));
    auto tv = tensor(vt, dextents<int, 2>(D, C));
    auto tp = tensor(sp, dextents<int, 2>(C, R));
    using mpp::tensor_ops::matmul2d; using mpp::tensor_ops::matmul2d_descriptor;
    matmul2d<matmul2d_descriptor(R, C, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<NSG>> qk;
    matmul2d<matmul2d_descriptor(R, D, C%16 ? static_cast<int>(dynamic_extent) : C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> pv;
    auto cs = qk.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    auto co = pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < co.get_capacity(); ++i) if (co.is_valid_element(i)) co[i] = 0;
    float S[NR];
    for (int j = 0; j < NR; ++j) S[j] = 0;
    for (int i = me; i < R; i += NSG*32) top[i] = -FLT_MAX/2;
    if (me == 0) flag[0] = -1;
    const auto load = [&](device const half * from, threadgroup half * to, int at) {
        #pragma clang loop unroll(full)
        for (int i = me; i < C*D/4; i += NSG*32) {
            const int row = list[at + i/(D/4)];
            ((threadgroup half4 *)to)[i] = row < 0 ? half4(0) : ((device const half4 *)(from + row*step))[i%(D/4)];
        }
    };
    const auto load_mask = [&](int at) {
        #pragma clang loop unroll(full)
        for (int i = me; i < W*C; i += NSG*32) {
            const int row = list[at + i%C];
            bias[i] = row < 0 ? -HUGE_VALH : mask[(tg.x*W + i/C)*a.keys + row];
        }
    };
    bool more = a.stride > 0 && list[0] >= 0;
    if (more) { load(k, kt, 0); load_mask(0); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int at = 0; more; at += C) {
        qk.run(tq, tk, cs);
        bool over = false;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cs.get_capacity(); ++i) if (cs.is_valid_element(i)) {
            auto p = cs.get_multidimensional_index(i);
            const half b = bias[p[1]/G*C + p[0]];
            const float x = cs[i] + float(b) - top[p[1]];
            over |= b != -HUGE_VALH && x > 8;
            sp[p[1]*C + p[0]] = b == -HUGE_VALH ? 0.h : half(exp(min(x, 8.f)));
        }
        if (over) flag[0] = at;
        if (TWO) load(v, vt, at);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (flag[0] == at) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cs.get_capacity(); ++i) if (cs.is_valid_element(i)) {
                auto p = cs.get_multidimensional_index(i);
                const half b = bias[p[1]/G*C + p[0]];
                ss[p[1]*C + p[0]] = b == -HUGE_VALH ? -FLT_MAX : cs[i] + float(b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < NR; ++j) {
                const int r = j*NSG + sg;
                float m = -FLT_MAX;
                for (int c = lane; c < C; c += 32) m = max(m, ss[r*C + c]);
                m = simd_max(m);
                const float old = top[r];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const float next = m > old + 8 ? m : old, g = next == old ? 1.f : exp(old - next);
                S[j] *= g;
                if (lane == 0) { top[r] = next; gain[r] = g; }
                for (int c = lane; c < C; c += 32) { const float x = ss[r*C + c]; sp[r*C + c] = x == -FLT_MAX ? 0.h : half(exp(x - next)); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < co.get_capacity(); ++i) if (co.is_valid_element(i)) co[i] *= gain[co.get_multidimensional_index(i)[1]];
        }
        if (!TWO) { load(v, vt, at); threadgroup_barrier(mem_flags::mem_threadgroup); }
        pv.run(tp, tv, co);
        #pragma clang loop unroll(full)
        for (int j = 0; j < NR; ++j) {
            float sum = 0;
            for (int c = lane; c < C; c += 32) sum += float(sp[(j*NSG + sg)*C + c]);
            S[j] += simd_sum(sum);
        }
        more = at + C < a.stride && list[at + C] >= 0;
        if (!TWO) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (more) { load(k, kt, at + C); load_mask(at + C); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int j = 0; j < NR; ++j) if (lane == 0) gain[j*NSG + sg] = S[j] == 0 ? 0 : 1/S[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < co.get_capacity(); ++i) if (co.is_valid_element(i)) {
        auto p = co.get_multidimensional_index(i);
        dst[((tg.x*W + p[1]/G)*a.heads + tg.y*G + p[1]%G)*D + p[0]] = co[i]*gain[p[1]];
    }
}
#define SHARED(W, C, N, P, X, NAME) template [[host_name(NAME)]] kernel decltype(shared_groups<W, C, N, P, X>) shared_groups<W, C, N, P, X>;
SHARED(2, 32, 8, 1, 0, "shared_w2_c32_g8")
#define LAPPED(W, C, N, T, NAME) template [[host_name(NAME)]] kernel decltype(overlapped<W, C, N, T>) overlapped<W, C, N, T>;
LAPPED(2, 16, 8, 1, "lapped_w2_c16_g8_1")
LAPPED(2, 32, 8, 0, "lapped_w2_c32_g8_0")
LAPPED(2, 16, 8, 0, "lapped_w2_c16_g8_0")
LAPPED(4, 32, 8, 0, "lapped_w4_c32_g8_0")
)METAL";

struct Args { int keys, queries, heads, kvheads, window, stride; float scale; };
struct Kind { const char * name; int w, c, g; bool lone; int panels; };

int main(int argc, char ** argv) { @autoreleasepool {
    const char * only = argc > 1 ? argv[1] : "";
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions * options = [MTLCompileOptions new];
    options.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    NSError * error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SOURCE) options:options error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](const char * name) {
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(name)] error:&error];
        if (!p) fprintf(stderr, "%s: %s\n", name, error.localizedDescription.UTF8String);
        return p;
    };
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    auto buffer = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    const Kind kinds[] = {{"shared_w2_c32_g8", 2, 32, 8, false, 1}, {"lapped_w2_c16_g8_1", 2, 16, 8, true, 1}, {"lapped_w2_c32_g8_0", 2, 32, 8, true, 0}, {"lapped_w2_c16_g8_0", 2, 16, 8, true, 0}, {"lapped_w4_c32_g8_0", 4, 32, 8, true, 0}};
    const int queries = 2048, heads = 16, kvheads = 2, D = 256, top = 2048, pool = 4;
    for (int keys : {16384}) {
        id<MTLBuffer> q = buffer(size_t(queries)*heads*D*4), qh = buffer(size_t(queries)*heads*D*2), k = buffer(size_t(keys)*kvheads*D*2), v = buffer(size_t(keys)*kvheads*D*2);
        id<MTLBuffer> mask = buffer(size_t(queries)*keys*2), list = buffer(size_t(queries)*(top + 256)*4*2), dst = buffer(size_t(queries)*heads*D*4);
        for (size_t i = 0; i < size_t(queries)*heads*D; ++i) ((float *)q.contents)[i] = normal(rng);
        for (size_t i = 0; i < size_t(keys)*kvheads*D; ++i) { ((__fp16 *)k.contents)[i] = normal(rng); ((__fp16 *)v.contents)[i] = normal(rng); }
        // Selections: a lasting preference per block, a slowly moving part and fresh noise.
        const int pools = keys/pool;
        std::vector<float> fixed(pools), slow(pools), score(pools);
        for (auto & x : fixed) x = normal(rng);
        for (auto & x : slow) x = normal(rng);
        __fp16 * m = (__fp16 *)mask.contents;
        for (int n = 0; n < queries; ++n) {
            for (int p = 0; p < pools; ++p) { slow[p] = 0.95f*slow[p] + 0.312f*normal(rng); score[p] = 0.8f*fixed[p] + 0.8f*slow[p] + 0.55f*normal(rng); }
            std::vector<float> sorted(score);
            const int keep = std::min(top/pool, pools);
            std::nth_element(sorted.begin(), sorted.begin() + keep - 1, sorted.end(), std::greater<float>());
            for (int i = 0; i < keys; ++i) m[size_t(n)*keys + i] = score[i/pool] >= sorted[keep - 1] ? 0.f : -INFINITY;
        }
        for (const Kind & kind : kinds) {
            if (*only && !strstr(kind.name, only)) continue;
            id<MTLComputePipelineState> main_ = pipe(kind.name), load = pipe("load_queries"), pick = pipe("union_rows");
            if (!main_) continue;
            Args a{keys, queries, heads, kvheads, kind.w, std::min((keys + 127)/128*128, kind.w*(top + 128)), 1/16.f};
            const int R = kind.w*8;
            size_t mem = kind.lone ? kind.c*D*2*(1 + kind.panels) + R*kind.c*6 + kind.w*kind.c*2 + R*8 + 16 : R*kind.c*6 + R*4 + 16 + kind.c*D*2/kind.panels;
            mem = (mem + 15)/16*16;
            if (mem > dev.maxThreadgroupMemoryLength || kind.g*32 > (int)main_.maxTotalThreadsPerThreadgroup) { printf("%s skipped: %zu bytes, %d threads\n", kind.name, mem, (int)main_.maxTotalThreadsPerThreadgroup); continue; }
            std::vector<double> t[3];
            for (int r = -2; r < 9; ++r) {
                for (int part = 0; part < 3; ++part) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setBytes:&a length:sizeof a atIndex:0];
                    if (part == 0) {
                        [e setComputePipelineState:load]; [e setBuffer:q offset:0 atIndex:1]; [e setBuffer:qh offset:0 atIndex:2];
                        [e dispatchThreads:MTLSizeMake(D/4, queries*heads, 1) threadsPerThreadgroup:MTLSizeMake(64, 8, 1)];
                    } else if (part == 1) {
                        [e setComputePipelineState:pick]; [e setBuffer:mask offset:0 atIndex:1]; [e setBuffer:list offset:0 atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(queries/kind.w, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [e setComputePipelineState:main_];
                        id<MTLBuffer> all[] = {qh, k, v, mask, list, dst};
                        for (int i = 0; i < 6; ++i) [e setBuffer:all[i] offset:0 atIndex:i + 1];
                        [e setThreadgroupMemoryLength:mem atIndex:0];
                        [e dispatchThreadgroups:MTLSizeMake(queries/kind.w, kvheads, 1) threadsPerThreadgroup:MTLSizeMake(32*kind.g, 1, 1)];
                    }
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
                    if (r >= 0) t[part].push_back(1000*(cb.GPUEndTime - cb.GPUStartTime));
                }
            }
            double err = 0, ref = 0;
            for (int n : {0, 5, 1000, 2047}) for (int h : {0, 7, 8, 13}) {
                std::vector<double> o(D); double sum = 0; std::vector<double> s(keys, -1e30); double best = -1e30;
                for (int i = 0; i < keys; ++i) if (m[size_t(n)*keys + i] == 0) {
                    double x = 0; for (int d = 0; d < D; ++d) x += double((__fp16)(((float *)q.contents)[(size_t(n)*heads + h)*D + d]/16))*((__fp16 *)k.contents)[(size_t(i)*kvheads + h/8)*D + d];
                    s[i] = x; best = std::max(best, x);
                }
                for (int i = 0; i < keys; ++i) if (s[i] > -1e29) { const double p = std::exp(s[i] - best); sum += p; for (int d = 0; d < D; ++d) o[d] += p*((__fp16 *)v.contents)[(size_t(i)*kvheads + h/8)*D + d]; }
                for (int d = 0; d < D; ++d) { const double x = ((float *)dst.contents)[(size_t(n)*heads + h)*D + d] - o[d]/sum; err += x*x; ref += o[d]*o[d]/sum/sum; }
            }
            double shared = 0;
            for (int w = 0; w < queries/kind.w; ++w) { const int * l = (const int *)list.contents + size_t(w)*a.stride; int c = 0; while (c < a.stride && l[c] >= 0) ++c; shared += c; }
            for (auto & x : t) std::sort(x.begin(), x.end());
            printf("%5d keys %-22s union %5.0f  queries %.3f  list %.3f  attention %.3f ms  relative error %.6f\n", keys, kind.name, shared*kind.w/queries, t[0][4], t[1][4], t[2][4], std::sqrt(err/ref));
            fflush(stdout);
        }
    }
} }
