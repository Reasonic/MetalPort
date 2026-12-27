// Model-free screen: gated delta net over a 4,096-token prompt piece, second round with larger blocks (plan2, wide). 32 value heads, 16 key heads, 128 x 128 states.
// "exact" kernels keep the engine's arithmetic. "block" kernels solve B steps at a time with matrix products:
// same recurrence, other rounding. All outputs and states are compared with the engine's kernel and with FP64.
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
struct Args { int T, H, KH, ns; };   // ns: floats from one step to the next in q, k and v
#define BUFFERS constant Args & a [[buffer(0)]], device float * q [[buffer(1)]], device float * k [[buffer(2)]], \
    device float * v [[buffer(3)]], device const float * g [[buffer(4)]], device const float * b [[buffer(5)]], \
    device const float * s [[buffer(6)]], device float * dst [[buffer(7)]], device float * end [[buffer(8)]]

template<int rows, int NSG>
kernel void exact(BUFFERS, uint2 tg [[threadgroup_position_in_grid]], uint tx [[thread_index_in_simdgroup]], uint ty [[simdgroup_index_in_threadgroup]]) {
    constexpr int S_v = 128;
    const uint head = tg.y, row = (tg.x*NSG + ty)*rows, state = (head*S_v + row)*S_v + tx*4;
    const float scale = 1.0f/sqrt((float)S_v);
    device const float * query = q + (head%a.KH)*S_v + tx*4, * key = k + (head%a.KH)*S_v + tx*4, * val = v + head*S_v + row;
    device float * y = dst + head*S_v + row;
    float4 acc[rows];
    FOR_UNROLL (short r = 0; r < rows; ++r) acc[r] = *(device const packed_float4 *)(s + state + r*S_v);
    float next_decay = exp(g[head]), next_beta = b[head];
    for (int t = 0; t < a.T; ++t) {
        const float decay = next_decay, beta = next_beta;
        if (t + 1 < a.T) { next_decay = exp(g[head + (t+1)*a.H]); next_beta = b[head + (t+1)*a.H]; }
        const float4 kt = *(device const packed_float4 *)(key + t*a.ns), qt = *(device const packed_float4 *)(query + t*a.ns);
        FOR_UNROLL (short r = 0; r < rows; ++r) {
            acc[r] *= decay;
            float proj = 0;
            FOR_UNROLL (short j = 0; j < 4; ++j) proj += acc[r][j]*kt[j];
            const float residual = (val[t*a.ns + r] - simd_sum(proj))*beta;
            acc[r] += kt*residual;
            float score = 0;
            FOR_UNROLL (short j = 0; j < 4; ++j) score += acc[r][j]*qt[j];
            score = simd_sum(score);
            if (tx == 0) y[t*a.H*S_v + r] = score*scale;
        }
    }
    FOR_UNROLL (short r = 0; r < rows; ++r) *(device packed_float4 *)(end + state + r*S_v) = acc[r];
}

// R value rows of one head, B steps at a time, S SIMD groups.
template<int R, int B, int S>
kernel void block(BUFFERS, threadgroup float * A [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort me [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int D = 128, NT = 32*S;
    threadgroup float * P = A + R*D, * Y = P + B*R;          // [B][R] projections of the state on keys and queries
    threadgroup float * KK = Y + B*R, * QK = KK + B*B;       // [B][B]
    threadgroup float * X = QK + B*B;                        // [B][R] updates
    const uint head = tg.y, row = tg.x*R;
    device const float * from = s + (head*D + row)*D;
    device float * to = end + (head*D + row)*D;
    for (int i = me; i < R*D/4; i += NT) ((threadgroup float4 *)A)[i] = ((device const float4 *)from)[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q += (head%a.KH)*D; k += (head%a.KH)*D; v += head*D + row;
    const float scale = 1.0f/sqrt((float)D);
    matmul2d<matmul2d_descriptor(B, R, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<S>> look;
    matmul2d<matmul2d_descriptor(B, B, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<S>> gram;
    matmul2d<matmul2d_descriptor(R, D, B, true, false, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<S>> put;
    auto tA = tensor(A, dextents<int, 2>(D, R));
    auto tP = tensor(P, dextents<int, 2>(R, B)), tY = tensor(Y, dextents<int, 2>(R, B)), tX = tensor(X, dextents<int, 2>(R, B));
    auto tKK = tensor(KK, dextents<int, 2>(B, B)), tQK = tensor(QK, dextents<int, 2>(B, B));
    for (int t0 = 0; t0 < a.T; t0 += B) {
        auto tk = tensor(k + ulong(t0)*a.ns, dextents<int, 2>(D, B), array<int, 2>({1, a.ns}));
        auto tq = tensor(q + ulong(t0)*a.ns, dextents<int, 2>(D, B), array<int, 2>({1, a.ns}));
        {
            auto p = look.template get_destination_cooperative_tensor<decltype(tk), decltype(tA), float>();
            look.run(tk, tA, p); p.store(tP);
            look.run(tq, tA, p); p.store(tY);
            auto c = gram.template get_destination_cooperative_tensor<decltype(tk), decltype(tk), float>();
            gram.run(tk, tk, c); c.store(tKK);
            gram.run(tq, tk, c); c.store(tQK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Decay between two steps of the block, as running products.
        float gain[B];
        FOR_UNROLL (int t = 0; t < B; ++t) gain[t] = exp(g[head + (t0 + t)*a.H]);
        // Forward substitution. Each lane owns one value row (R <= 32) or R/32 of them.
        constexpr int J = R/32;
        if (sg < J) {
            float x[B];
            const int r = sg*32 + lane;
            float all = 1;
            for (int t = 0; t < B; ++t) {
                all *= gain[t];
                float sum = P[t*R + r]*all, c = 1;
                for (int u = t - 1; u >= 0; --u) { c *= gain[u + 1]; sum += (c*KK[t*B + u])*x[u]; }
                x[t] = (v[(t0 + t)*a.ns + r] - sum)*b[head + (t0 + t)*a.H];
                X[t*R + r] = x[t];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = 0; t < B; ++t) if (t%(S/J) == sg/J) {
            const int r = (sg%J)*32 + lane;
            float sum = X[t*R + r]*QK[t*B + t], c = 1;
            for (int u = t - 1; u >= 0; --u) { c *= gain[u + 1]; sum += (c*QK[t*B + u])*X[u*R + r]; }
            c *= gain[0];
            dst[((t0 + t)*a.H + head)*D + row + r] = (sum + Y[t*R + r]*c)*scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float all = 1;
        for (int t = B - 1; t >= 0; --t) {
            if (t%S == sg) for (int r = lane; r < R; r += 32) X[t*R + r] *= all;
            all *= gain[t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto d = put.template get_destination_cooperative_tensor<decltype(tX), decltype(tk), float>();
        put.run(tX, tk, d);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (ushort i = 0; i < d.get_capacity(); ++i) if (d.is_valid_element(i)) {
            auto p = d.get_multidimensional_index(i);
            A[p[1]*D + p[0]] = A[p[1]*D + p[0]]*all + d[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = me; i < R*D/4; i += NT) ((device float4 *)to)[i] = ((threadgroup float4 *)A)[i];
}
// Two passes. The plan solves the triangular part of every block once per head: with X = v - decayed K A,
// the block's outputs are decayed Q A + M X and the state gains (U X)^T K.
template<int B>
kernel void plan(BUFFERS, device float * out [[buffer(9)]], threadgroup float * KK [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int D = 128;
    threadgroup float * QK = KK + B*B;
    const uint head = tg.y, t0 = tg.x*B;
    const float scale = 1.0f/sqrt((float)D);
    k += ulong(t0)*a.ns + (head%a.KH)*D; q += ulong(t0)*a.ns + (head%a.KH)*D;
    out += (ulong(head)*(a.T/B) + tg.x)*2*B*B;
    matmul2d<matmul2d_descriptor(B, B, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<1>> gram;
    auto tk = tensor(k, dextents<int, 2>(D, B), array<int, 2>({1, a.ns}));
    auto tq = tensor(q, dextents<int, 2>(D, B), array<int, 2>({1, a.ns}));
    auto c0 = gram.template get_destination_cooperative_tensor<decltype(tk), decltype(tk), float>();
    gram.run(tk, tk, c0); c0.store(tensor(KK, dextents<int, 2>(B, B)));
    gram.run(tq, tk, c0); c0.store(tensor(QK, dextents<int, 2>(B, B)));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float gain[B];
    FOR_UNROLL (int t = 0; t < B; ++t) gain[t] = exp(g[head + (t0 + t)*a.H]);
    for (int j = lane; j < B; j += 32) {
        float x[B];
        for (int t = 0; t < B; ++t) {
            float sum = t == j, c = 1;
            for (int u = t - 1; u >= j; --u) { c *= gain[u + 1]; sum -= (c*KK[t*B + u])*x[u]; }
            x[t] = t < j ? 0.f : sum*b[head + (t0 + t)*a.H];
            float y = 0; c = 1;
            for (int u = t; u >= j; --u) { y += (c*QK[t*B + u])*x[u]; c *= gain[u]; }
            out[B*B + t*B + j] = y*scale;
        }
        float all = 1;
        for (int t = B - 1; t >= 0; --t) { out[t*B + j] = x[t]*all; all *= gain[t]; }
    }
}
// R value rows of one head. LOCAL keeps the state in threadgroup memory, otherwise it lives in the output buffer.
template<int R, int B, int S, bool LOCAL>
kernel void apply(BUFFERS, device float * pre [[buffer(9)]], threadgroup float * X [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort me [[thread_index_in_threadgroup]]) {
    constexpr int D = 128;
    threadgroup float * local = X + R*B;                   // X: [R][B], then the update as [B][R]
    const uint head = tg.y, row = tg.x*R;
    s += (head*D + row)*D; end += (head*D + row)*D;
    q += (head%a.KH)*D; k += (head%a.KH)*D; v += head*D + row; dst += head*D + row;
    pre += ulong(head)*(a.T/B)*2*B*B;
    const float scale = 1.0f/sqrt((float)D);
    matmul2d<matmul2d_descriptor(B, R, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> look;
    matmul2d<matmul2d_descriptor(R, D, B, true, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> put;
    auto tX = tensor(X, dextents<int, 2>(B, R)), tZ = tensor(X, dextents<int, 2>(R, B)), tL = tensor(local, dextents<int, 2>(D, R));
    auto tA = tensor(end, dextents<int, 2>(D, R));
    auto shape = tensor(k, dextents<int, 2>(D, B), array<int, 2>({1, a.ns}));
    auto A = put.template get_destination_cooperative_tensor<decltype(tZ), decltype(shape), float>();
    FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) { auto p = A.get_multidimensional_index(i); A[i] = s[p[1]*D + p[0]]; }
    if (LOCAL) A.store(tL); else A.store(tA);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (int t0 = 0; t0 < a.T; t0 += B) {
        auto tk = tensor(k + ulong(t0)*a.ns, dextents<int, 2>(D, B), array<int, 2>({1, a.ns}));
        auto tq = tensor(q + ulong(t0)*a.ns, dextents<int, 2>(D, B), array<int, 2>({1, a.ns}));
        auto tU = tensor(pre + ulong(t0/B)*2*B*B, dextents<int, 2>(B, B)), tM = tensor(pre + ulong(t0/B)*2*B*B + B*B, dextents<int, 2>(B, B));
        float gain[B], all = 1;
        FOR_UNROLL (int t = 0; t < B; ++t) { all *= exp(g[head + (t0 + t)*a.H]); gain[t] = all; }
        auto p = look.template get_destination_cooperative_tensor<decltype(tk), decltype(tL), float>();
        auto y = look.template get_destination_cooperative_tensor<decltype(tk), decltype(tL), float>();
        FOR_UNROLL (ushort i = 0; i < p.get_capacity(); ++i) if (p.is_valid_element(i)) { p[i] = 0; y[i] = 0; }
        if (LOCAL) { look.run(tk, tL, p); look.run(tq, tL, y); } else { look.run(tk, tA, p); look.run(tq, tA, y); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (ushort i = 0; i < p.get_capacity(); ++i) if (p.is_valid_element(i)) {
            auto at = p.get_multidimensional_index(i);
            X[at[0]*B + at[1]] = v[(t0 + at[1])*a.ns + at[0]] - p[i]*gain[at[1]];
            y[i] *= gain[at[1]]*scale;
            p[i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        look.run(tM, tX, y); look.run(tU, tX, p);
        y.store(tensor(dst + ulong(t0)*a.H*D, dextents<int, 2>(R, B), array<int, 2>({1, a.H*D})));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p.store(tZ);
        FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) A[i] *= all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        put.run(tZ, tk, A);
        if (LOCAL) A.store(tL); else A.store(tA);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    if (LOCAL) A.store(tA);
}

// Larger blocks. The triangular system of N steps is inverted by doubling from 16 with matrix products, the decays come from
// exact fixed-point sums. out per head and block: U [N][N], M [N][N], decay from the block's start [N].
template<int N, int S>
kernel void plan2(BUFFERS, device float * out [[buffer(9)]], device float * work [[buffer(10)]], threadgroup long * pre [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort me [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int D = 128, B = 16, NT = 32*S;
    const uint head = tg.y, t0 = tg.x*N;
    const float scale = 1.0f/sqrt((float)D);
    k += ulong(t0)*a.ns + (head%a.KH)*D; q += ulong(t0)*a.ns + (head%a.KH)*D;
    g += head + t0*a.H; b += head + t0*a.H;
    const ulong slot = ulong(head)*(a.T/N) + tg.x;
    out += slot*(2*N*N + N); work += slot*2*N*N;
    device float * E = out, * M = out + N*N, * fade = M + N*N, * L = work, * Q = work + N*N;
    if (me == 0) { long sum = 0; for (int t = 0; t < N; ++t) { sum += long(clamp(g[t*a.H], -1e5f, 1e5f)*1099511627776.0f); pre[t] = sum; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const auto decay = [&](int t, int u) { return exp(float(pre[t] - pre[u])*9.094947017729282e-13f); };
    for (int t = me; t < N; t += NT) fade[t] = exp(float(pre[t])*9.094947017729282e-13f);
    matmul2d<matmul2d_descriptor(N, N, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<S>> gram;
    auto tk = tensor(k, dextents<int, 2>(D, N), array<int, 2>({1, a.ns}));
    auto tq = tensor(q, dextents<int, 2>(D, N), array<int, 2>({1, a.ns}));
    auto tL = tensor(L, dextents<int, 2>(N, N)), tQ = tensor(Q, dextents<int, 2>(N, N));
    {
        auto c = gram.template get_destination_cooperative_tensor<decltype(tk), decltype(tk), float>();
        gram.run(tk, tk, c);
        FOR_UNROLL (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) { auto p = c.get_multidimensional_index(i); const int u = p[0], t = p[1]; c[i] = u < t ? c[i]*decay(t, u)*b[t*a.H] : 0.f; }
        c.store(tL);
        gram.run(tq, tk, c);
        FOR_UNROLL (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) { auto p = c.get_multidimensional_index(i); const int u = p[0], t = p[1]; c[i] = u <= t ? c[i]*decay(t, u)*scale : 0.f; }
        c.store(tQ);
    }
    threadgroup_barrier(mem_flags::mem_device);
    // Diagonal blocks of 16, one column per lane.
    for (int j = me; j < N; j += NT) {
        const int at = j/B*B, col = j - at;
        float x[B];
        FOR_UNROLL (int t = 0; t < B; ++t) {
            float sum = t == col ? 1.f : 0.f;
            FOR_UNROLL (int u = 0; u < t; ++u) sum -= L[(at + t)*N + at + u]*x[u];
            x[t] = t < col ? 0.f : sum;
        }
        FOR_UNROLL (int t = 0; t < N/B; ++t) FOR_UNROLL (int r = 0; r < B; ++r) E[(t*B + r)*N + j] = t*B == at ? x[r] : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_device);
    // E21 = -E22 L21 E11. The unused upper part of L holds the product in between.
#define STEP(m) for (int at = 0; at + 2*m <= N; at += 2*m) { \
        matmul2d<matmul2d_descriptor(m, m, m, false, false, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<S>> op; \
        const auto pitch = array<int, 2>({1, N}); const auto size = dextents<int, 2>(m, m); \
        auto E11 = tensor(E + at*N + at, size, pitch), E22 = tensor(E + (at + m)*N + at + m, size, pitch), E21 = tensor(E + (at + m)*N + at, size, pitch); \
        auto L21 = tensor(L + (at + m)*N + at, size, pitch), tmp = tensor(L + at*N + at + m, size, pitch); \
        auto c = op.template get_destination_cooperative_tensor<decltype(L21), decltype(E11), float>(); \
        op.run(L21, E11, c); c.store(tmp); threadgroup_barrier(mem_flags::mem_device); \
        op.run(E22, tmp, c); FOR_UNROLL (ushort i = 0; i < c.get_capacity(); ++i) c[i] = -c[i]; c.store(E21); threadgroup_barrier(mem_flags::mem_device); }
    STEP(16)
    if (N >= 64) STEP(32)
    if (N >= 128) STEP(64)
#undef STEP
    for (int i = me; i < N*N; i += NT) E[i] *= b[(i%N)*a.H];
    threadgroup_barrier(mem_flags::mem_device);
    {
        matmul2d<matmul2d_descriptor(N, N, N, false, false, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<S>> op;
        auto tE = tensor(E, dextents<int, 2>(N, N));
        auto c = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tE), float>();
        op.run(tQ, tE, c); c.store(tensor(M, dextents<int, 2>(N, N)));
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int i = me; i < N*N; i += NT) E[i] *= decay(N - 1, i/N);
}
// R rows of one head. MODE 0: state in the output buffer. 1: state and X in threadgroup memory. 2: only the state is there.
#define APPLY2(NAME, AS_A, AS_X, PLACE_A, PLACE_X) \
template<int R, int B, int S, int OFF> \
kernel void NAME(BUFFERS, device float * pre [[buffer(9)]], device float * space [[buffer(11)]], threadgroup float * tm [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    constexpr int D = 128; \
    const uint head = tg.y, row = tg.x*R; \
    s += (head*D + row)*D; end += (head*D + row)*D; space += (head*D + row)*B; \
    AS_X float * X = PLACE_X; AS_A float * local = PLACE_A; \
    q += (head%a.KH)*D; k += (head%a.KH)*D; v += head*D + row; dst += head*D + row; \
    pre += ulong(head)*(a.T/B)*(2*B*B + B); \
    const float scale = 1.0f/sqrt((float)D); \
    matmul2d<matmul2d_descriptor(B, R, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> look; \
    matmul2d<matmul2d_descriptor(R, D, B, true, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> put; \
    const auto all_flags = mem_flags::mem_threadgroup | mem_flags::mem_device; \
    auto tX = tensor(X, dextents<int, 2>(B, R)), tZ = tensor(X, dextents<int, 2>(R, B)); \
    auto tL = tensor(local, dextents<int, 2>(D, R)); \
    auto shape = tensor(k, dextents<int, 2>(D, B), array<int, 2>({1, a.ns})); \
    auto A = put.template get_destination_cooperative_tensor<decltype(tZ), decltype(shape), float>(); \
    FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) { auto p = A.get_multidimensional_index(i); A[i] = s[p[1]*D + p[0]]; } \
    A.store(tL); \
    threadgroup_barrier(all_flags); \
    for (int t0 = 0; t0 < a.T; t0 += B, pre += 2*B*B + B) { \
        auto tk = tensor(k + ulong(t0)*a.ns, dextents<int, 2>(D, B), array<int, 2>({1, a.ns})); \
        auto tq = tensor(q + ulong(t0)*a.ns, dextents<int, 2>(D, B), array<int, 2>({1, a.ns})); \
        auto tU = tensor(pre, dextents<int, 2>(B, B)), tM = tensor(pre + B*B, dextents<int, 2>(B, B)); \
        device const float * fade = pre + 2*B*B; \
        auto p = look.template get_destination_cooperative_tensor<decltype(tk), decltype(tL), float>(); \
        auto y = look.template get_destination_cooperative_tensor<decltype(tk), decltype(tL), float>(); \
        FOR_UNROLL (ushort i = 0; i < p.get_capacity(); ++i) if (p.is_valid_element(i)) { p[i] = 0; y[i] = 0; } \
        if (!(OFF & 1)) look.run(tk, tL, p); if (!(OFF & 2)) look.run(tq, tL, y); \
        threadgroup_barrier(all_flags); \
        FOR_UNROLL (ushort i = 0; i < p.get_capacity(); ++i) if (p.is_valid_element(i)) { \
            auto at = p.get_multidimensional_index(i); const float f = fade[at[1]]; \
            X[at[0]*B + at[1]] = v[(t0 + at[1])*a.ns + at[0]] - p[i]*f; \
            y[i] *= f*scale; p[i] = 0; \
        } \
        threadgroup_barrier(all_flags); \
        if (!(OFF & 4)) { look.run(tM, tX, y); look.run(tU, tX, p); } \
        if (!(OFF & 8)) y.store(tensor(dst + ulong(t0)*a.H*D, dextents<int, 2>(R, B), array<int, 2>({1, a.H*D}))); \
        threadgroup_barrier(all_flags); \
        p.store(tZ); \
        const float all = fade[B - 1]; \
        FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) A[i] *= all; \
        threadgroup_barrier(all_flags); \
        if (!(OFF & 16)) put.run(tZ, tk, A); \
        if (!(OFF & 32)) A.store(tL); \
        threadgroup_barrier(all_flags); \
    } \
    A.store(tensor(end, dextents<int, 2>(D, R))); \
}
APPLY2(wide0, device, threadgroup, end, tm)
APPLY2(wide1, threadgroup, threadgroup, tm + R*B, tm)
APPLY2(wide2, threadgroup, device, tm, space)
APPLY2(wide3, device, device, end, space)
#define PL(N, S) template [[host_name("plan2_" #N "_" #S)]] kernel decltype(plan2<N, S>) plan2<N, S>;
#define WI(M, R, B, S, O) template [[host_name("wide" #M "_" #R "_" #B "_" #S "_" #O)]] kernel decltype(wide##M<R, B, S, O>) wide##M<R, B, S, O>;
#define N(B) template [[host_name("plan_" #B)]] kernel decltype(plan<B>) plan<B>;
#define A(R, B, S, L) template [[host_name("apply_" #R "_" #B "_" #S "_" #L)]] kernel decltype(apply<R, B, S, L>) apply<R, B, S, L>;
// Three passes. "pack" lays keys and queries of B steps next to each other as KT, "solve" is "plan" on those rows with
// both results stacked, and "sweep" needs only two products against 2B rows plus the state update per block.
template<int B, typename KT>
kernel void pack(BUFFERS, device vec<KT, 4> * kq [[buffer(10)]], uint3 at [[thread_position_in_grid]]) {
    const ulong from = ulong(at.y)*a.ns + at.z*128 + at.x*4;
    device vec<KT, 4> * to = kq + (ulong(at.z)*(a.T/B) + at.y/B)*2*B*32 + (at.y%B)*32 + at.x;
    to[0]    = vec<KT, 4>(*(device const packed_float4 *)(k + from));
    to[B*32] = vec<KT, 4>(*(device const packed_float4 *)(q + from));
}
template<int B, typename KT, typename UT>
kernel void solve(BUFFERS, device UT * out [[buffer(9)]], device KT * kq [[buffer(10)]], threadgroup float * G [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int D = 128;
    const uint head = tg.y, t0 = tg.x*B;
    const float scale = 1.0f/sqrt((float)D);
    out += (ulong(head)*(a.T/B) + tg.x)*2*B*B;
    kq += (ulong(head%a.KH)*(a.T/B) + tg.x)*2*B*D;
    matmul2d<matmul2d_descriptor(2*B, B, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<1>> gram;
    auto all2 = tensor(kq, dextents<int, 2>(D, 2*B)), keys = tensor(kq, dextents<int, 2>(D, B));
    auto c0 = gram.template get_destination_cooperative_tensor<decltype(all2), decltype(keys), float>();
    gram.run(all2, keys, c0); c0.store(tensor(G, dextents<int, 2>(B, 2*B)));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float gain[B];
    FOR_UNROLL (int t = 0; t < B; ++t) gain[t] = exp(g[head + (t0 + t)*a.H]);
    for (int j = lane; j < B; j += 32) {
        float x[B];
        for (int t = 0; t < B; ++t) {
            float sum = t == j, c = 1;
            for (int u = t - 1; u >= j; --u) { c *= gain[u + 1]; sum -= (c*G[t*B + u])*x[u]; }
            x[t] = t < j ? 0.f : sum*b[head + (t0 + t)*a.H];
            float y = 0; c = 1;
            for (int u = t; u >= j; --u) { y += (c*G[(B + t)*B + u])*x[u]; c *= gain[u]; }
            out[(B + t)*B + j] = UT(y*scale);
        }
        float all = 1;
        for (int t = B - 1; t >= 0; --t) { out[t*B + j] = UT(x[t]*all); all *= gain[t]; }
    }
}
template<int R, int B, int S, int LOCAL, typename KT, typename UT>
kernel void sweep(BUFFERS, device UT * um [[buffer(9)]], device KT * kq [[buffer(10)]], threadgroup float * X [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int D = 128;
    threadgroup float * local = X + R*B;
    const uint head = tg.y, row = tg.x*R;
    s += (head*D + row)*D; end += (head*D + row)*D; v += head*D + row; dst += head*D + row;
    um += ulong(head)*(a.T/B)*2*B*B; kq += ulong(head%a.KH)*(a.T/B)*2*B*D;
    const float scale = 1.0f/sqrt((float)D);
    matmul2d<matmul2d_descriptor(R, 2*B, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> look;
    matmul2d<matmul2d_descriptor(R, D, B, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> put;
    auto tX = tensor(X, dextents<int, 2>(B, R)), tL = tensor(local, dextents<int, 2>(D, R));
    auto tA = tensor(end, dextents<int, 2>(D, R));
    auto shape = tensor(kq, dextents<int, 2>(D, B));
    auto A = put.template get_destination_cooperative_tensor<decltype(tX), decltype(shape), float>();
    FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) { auto p = A.get_multidimensional_index(i); A[i] = s[p[1]*D + p[0]]; }
    if (LOCAL & 1) A.store(tL); else A.store(tA);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (int t0 = 0; t0 < a.T; t0 += B, um += 2*B*B, kq += 2*B*D) {
        auto both = tensor(kq, dextents<int, 2>(D, 2*B)), keys = tensor(kq, dextents<int, 2>(D, B));
        auto tU = tensor(um, dextents<int, 2>(B, 2*B));
        float gain[B], all = 1;
        FOR_UNROLL (int t = 0; t < B; ++t) { all *= exp(g[head + (t0 + t)*a.H]); gain[t] = all; }
        auto c = look.template get_destination_cooperative_tensor<decltype(tL), decltype(both), float>();
        FOR_UNROLL (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
        if (!(LOCAL & 2)) { if (LOCAL & 1) look.run(tL, both, c); else look.run(tA, both, c); }
        FOR_UNROLL (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) {
            auto at = c.get_multidimensional_index(i);
            const int t = at[0]%B;
            if (at[0] < B) { X[at[1]*B + t] = v[(t0 + t)*a.ns + at[1]] - c[i]*gain[t]; c[i] = 0; }
            else c[i] *= gain[t]*scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(LOCAL & 4)) look.run(tX, tU, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) {
            auto at = c.get_multidimensional_index(i);
            if (at[0] < B) X[at[1]*B + at[0]] = c[i]; else dst[ulong(t0 + at[0] - B)*a.H*D + at[1]] = c[i];
        }
        FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) A[i] *= all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!(LOCAL & 8)) put.run(tX, keys, A);
        if (LOCAL & 1) A.store(tL); else A.store(tA);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    if (LOCAL & 1) A.store(tA);
}
#define P(B, KT) template [[host_name("pack_" #B "_" #KT)]] kernel decltype(pack<B, KT>) pack<B, KT>;
#define O(B, KT, UT) template [[host_name("solve_" #B "_" #KT "_" #UT)]] kernel decltype(solve<B, KT, UT>) solve<B, KT, UT>;
#define W(R, B, S, L, KT, UT) template [[host_name("sweep_" #R "_" #B "_" #S "_" #L "_" #KT "_" #UT)]] kernel decltype(sweep<R, B, S, L, KT, UT>) sweep<R, B, S, L, KT, UT>;
#define E(R, S) template [[host_name("exact_" #R "_" #S)]] kernel decltype(exact<R, S>) exact<R, S>;
#define K(R, B, S) template [[host_name("block_" #R "_" #B "_" #S)]] kernel decltype(block<R, B, S>) block<R, B, S>;
@LIST@
)METAL";
struct Args { int T, H, KH, ns; };
struct Kind { char name[64]; int rows, B, S, mode, ps, off; bool wide; bool two, three; int local; int part; std::string pack, solve; };
int main(int argc, char ** argv) { @autoreleasepool {
    const int T = 4096, H = 32, KH = 16, D = 128, ns = 8192, L = 4;
    std::string list; std::vector<Kind> kinds;
    for (int i = 1; i < argc; ++i) {
        Kind k{}; char b[100];
        if (sscanf(argv[i], "e%d,%d", &k.rows, &k.S) == 2) { snprintf(b, 100, "E(%d, %d)\n", k.rows, k.S); snprintf(k.name, 64, "exact_%d_%d", k.rows, k.S); }
        else if (sscanf(argv[i], "b%d,%d,%d", &k.rows, &k.B, &k.S) == 3) { snprintf(b, 100, "K(%d, %d, %d)\n", k.rows, k.B, k.S); snprintf(k.name, 64, "block_%d_%d_%d", k.rows, k.B, k.S); }
        else if (int l; sscanf(argv[i], "a%d,%d,%d,%d", &k.rows, &k.B, &k.S, &l) == 4) {
            snprintf(b, 100, "N(%d)\n", k.B); if (list.find(b) == std::string::npos) list += b;
            k.two = true; k.local = l; snprintf(b, 100, "A(%d, %d, %d, %d)\n", k.rows, k.B, k.S, l); snprintf(k.name, 64, "apply_%d_%d_%d_%d", k.rows, k.B, k.S, l); }
        else if (int l, x; sscanf(argv[i], "s%d,%d,%d,%d,%d,%d", &k.rows, &k.B, &k.S, &l, &x, &k.part) == 6) {
            // x: 1 half keys and queries, 2 half solve matrices. part: 0 all, 1 only pack and solve
            const char * kt = x & 1 ? "half" : "float", * ut = x & 2 ? "half" : "float";
            k.three = true; k.local = l;
            snprintf(b, 100, "P(%d, %s)\n", k.B, kt); if (list.find(b) == std::string::npos) list += b;
            snprintf(b, 100, "O(%d, %s, %s)\n", k.B, kt, ut); if (list.find(b) == std::string::npos) list += b;
            snprintf(b, 100, "pack_%d_%s", k.B, kt); k.pack = b; snprintf(b, 100, "solve_%d_%s_%s", k.B, kt, ut); k.solve = b;
            snprintf(b, 100, "W(%d, %d, %d, %d, %s, %s)\n", k.rows, k.B, k.S, l, kt, ut); snprintf(k.name, 64, "sweep_%d_%d_%d_%d_%s_%s", k.rows, k.B, k.S, l, kt, ut); }
        else if (sscanf(argv[i], "w%d,%d,%d,%d,%d,%d,%d", &k.mode, &k.rows, &k.B, &k.S, &k.ps, &k.part, &k.off) >= 6) {   // memory mode, rows, steps, SIMD groups, groups of the plan, 1 = plan only, parts left out (bits)
            snprintf(b, 100, "PL(%d, %d)\n", k.B, k.ps); if (list.find(b) == std::string::npos) list += b;
            k.wide = true; snprintf(b, 100, "plan2_%d_%d", k.B, k.ps); k.pack = b;
            snprintf(b, 100, "WI(%d, %d, %d, %d, %d)\n", k.mode, k.rows, k.B, k.S, k.off); snprintf(k.name, 64, "wide%d_%d_%d_%d_%d", k.mode, k.rows, k.B, k.S, k.off); }
        else return 2;
        if (list.find(b) == std::string::npos) list += b; kinds.push_back(k);
    }
    std::string src = SOURCE; src.replace(src.find("@LIST@"), 6, list);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions * options = [MTLCompileOptions new];
    options.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    NSError * error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:options error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    auto buffer = [&](size_t n) { return [dev newBufferWithLength:n*4 options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(7); std::normal_distribution<float> normal;
    // qkv holds q, k and v of one step next to each other, as the convolution writes them.
    NSMutableArray<id<MTLBuffer>> * qkv = [NSMutableArray new], * g = [NSMutableArray new], * b = [NSMutableArray new], * s = [NSMutableArray new], * o = [NSMutableArray new], * e = [NSMutableArray new];
    for (int l = 0; l < L; ++l) {
        [qkv addObject:buffer(size_t(T)*ns)]; [g addObject:buffer(T*H)]; [b addObject:buffer(T*H)]; [s addObject:buffer(H*D*D)]; [o addObject:buffer(size_t(T)*H*D)]; [e addObject:buffer(H*D*D)];
        float * x = (float *)qkv[l].contents;
        std::vector<float> base(4096);
        for (auto & z : base) z = normal(rng);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 2*KH; ++h) { float * p = x + size_t(t)*ns + h*D; double n = 0; for (int i = 0; i < D; ++i) { p[i] = 0.6f*base[h*D + i] + normal(rng); n += p[i]*p[i]; } for (int i = 0; i < D; ++i) p[i] /= std::sqrt(n); }
            for (int i = 0; i < 4096; ++i) x[size_t(t)*ns + 4096 + i] = normal(rng);
            for (int h = 0; h < H; ++h) { ((float *)g[l].contents)[t*H + h] = -std::exp(-4 + 1.5f*normal(rng)); ((float *)b[l].contents)[t*H + h] = 1/(1 + std::exp(-1.5f*normal(rng))); }
        }
        for (int i = 0; i < H*D*D; ++i) ((float *)s[l].contents)[i] = 0.1f*normal(rng);
    }
    // FP64 reference for layer 0, heads 0 and 17.
    std::vector<double> want[2];
    for (int w = 0; w < 2; ++w) {
        const int h = w ? 17 : 0; want[w].resize(T*D);
        const float * x = (float *)qkv[0].contents;
        std::vector<double> S(D*D); for (int i = 0; i < D*D; ++i) S[i] = ((float *)s[0].contents)[h*D*D + i];
        for (int t = 0; t < T; ++t) {
            const float * q = x + size_t(t)*ns + (h%KH)*D, * k = q + KH*D, * v = x + size_t(t)*ns + 4096 + h*D;
            const double gain = std::exp(double(((float *)g[0].contents)[t*H + h])), beta = ((float *)b[0].contents)[t*H + h];
            for (int r = 0; r < D; ++r) { double * p = &S[r*D], z = 0, y = 0; for (int i = 0; i < D; ++i) { p[i] *= gain; z += p[i]*k[i]; } z = (v[r] - z)*beta; for (int i = 0; i < D; ++i) { p[i] += z*k[i]; y += p[i]*q[i]; } want[w][t*D + r] = y/std::sqrt(128.); }
        }
    }
    std::vector<id<MTLComputePipelineState>> ps, plans, packs, solves;
    id<MTLBuffer> rows = buffer(size_t(KH)*T*2*D);
    auto pipe = [&](const std::string & n) -> id<MTLComputePipelineState> { if (n.empty()) return nil; auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n.c_str())] error:&error]; if (!p) fprintf(stderr, "%s\n", n.c_str()); return p; };
    for (auto & k : kinds) { packs.push_back(pipe(k.pack)); solves.push_back(pipe(k.solve)); }
    id<MTLBuffer> big = buffer(size_t(H)*T*(2*128 + 1)), work = buffer(size_t(H)*T*2*128), space = buffer(size_t(H)*D*128);
    id<MTLBuffer> scratch = buffer(size_t(H)*T*2*64);
    for (auto & k : kinds) plans.push_back(k.two ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithFormat:@"plan_%d", k.B]] error:&error] : nil);
    for (auto & k : kinds) { id<MTLFunction> f = [lib newFunctionWithName:@(k.name)]; NSError * err = nil; ps.push_back(f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil); if (!ps.back()) fprintf(stderr, "%s %s\n", k.name, err.localizedDescription.UTF8String); }
    std::vector<std::vector<double>> times(kinds.size()); std::vector<std::string> notes(kinds.size());
    std::vector<float> ro[4], re[4];
    Args a{T, H, KH, ns};
    for (int round = -1; round < 7; ++round) for (size_t j = 0; j < kinds.size(); ++j) {
        const size_t n = round < 0 ? j : (j + round)%kinds.size(); auto & k = kinds[n];
        const int mem = k.wide ? ((k.mode == 1 || k.mode == 2 ? k.rows*D : 0) + (k.mode < 2 ? k.rows*k.B : 0))*4 : k.two || k.three ? (k.rows*k.B + (k.local & 1 ? k.rows*D : 0))*4 : k.B ? (k.rows*D + 3*k.B*k.rows + 2*k.B*k.B)*4 : 0;
        if (!ps[n] || mem > (int)dev.maxThreadgroupMemoryLength || k.S*32 > (int)ps[n].maxTotalThreadsPerThreadgroup) { if (round < 0) printf("%s skipped: %d bytes, %d threads\n", k.name, mem, ps[n] ? (int)ps[n].maxTotalThreadsPerThreadgroup : 0); continue; }
        id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
        [c setBytes:&a length:sizeof a atIndex:0];
        if (mem) [c setThreadgroupMemoryLength:(mem + 15)/16*16 atIndex:0];
        for (int l = 0; l < L; ++l) {
            [c setBuffer:qkv[l] offset:0 atIndex:1]; [c setBuffer:qkv[l] offset:KH*D*4 atIndex:2]; [c setBuffer:qkv[l] offset:4096*4 atIndex:3];
            [c setBuffer:g[l] offset:0 atIndex:4]; [c setBuffer:b[l] offset:0 atIndex:5]; [c setBuffer:s[l] offset:0 atIndex:6]; [c setBuffer:o[l] offset:0 atIndex:7]; [c setBuffer:e[l] offset:0 atIndex:8];
            if (round < 0) { memset(o[l].contents, 0, o[l].length); memset(e[l].contents, 0, e[l].length); }
            if (k.two) {
                [c setBuffer:scratch offset:0 atIndex:9]; [c setComputePipelineState:plans[n]]; [c setThreadgroupMemoryLength:2*k.B*k.B*4 atIndex:0];
                [c dispatchThreadgroups:MTLSizeMake(T/k.B, H, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [c setThreadgroupMemoryLength:(mem + 15)/16*16 atIndex:0];
            }
            if (k.wide) {
                [c setBuffer:big offset:0 atIndex:9]; [c setBuffer:work offset:0 atIndex:10]; [c setBuffer:space offset:0 atIndex:11]; [c setComputePipelineState:packs[n]];
                [c setThreadgroupMemoryLength:k.B*8 atIndex:0];
                [c dispatchThreadgroups:MTLSizeMake(T/k.B, H, 1) threadsPerThreadgroup:MTLSizeMake(32*k.ps, 1, 1)];
                if (mem) [c setThreadgroupMemoryLength:(mem + 15)/16*16 atIndex:0];
                if (k.part) continue;
            }
            if (k.three) {
                [c setBuffer:scratch offset:0 atIndex:9]; [c setBuffer:rows offset:0 atIndex:10];
                [c setComputePipelineState:packs[n]]; [c dispatchThreads:MTLSizeMake(D/4, T, KH) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                [c setComputePipelineState:solves[n]]; [c setThreadgroupMemoryLength:2*k.B*k.B*4 atIndex:0];
                [c dispatchThreadgroups:MTLSizeMake(T/k.B, H, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [c setThreadgroupMemoryLength:(mem + 15)/16*16 atIndex:0];
                if (k.part) continue;
            }
            [c setComputePipelineState:ps[n]];
            const int per = k.B ? k.rows : k.rows*k.S;
            [c dispatchThreadgroups:MTLSizeMake(D/per, H, 1) threadsPerThreadgroup:MTLSizeMake(32*k.S, 1, 1)];
        }
        [c endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
        if (round >= 0) { times[n].push_back(1000*(cb.GPUEndTime - cb.GPUStartTime)/L); continue; }
        long bad = 0; double err[2] = {}, all[2] = {}, e64 = 0, a64 = 0;
        for (int l = 0; l < L; ++l) {
            const float * y = (float *)o[l].contents, * z = (float *)e[l].contents;
            if (n == 0) { ro[l].assign(y, y + size_t(T)*H*D); re[l].assign(z, z + H*D*D); }
            for (size_t i = 0; i < ro[l].size(); ++i) { bad += memcmp(y + i, &ro[l][i], 4) != 0; err[0] += double(y[i] - ro[l][i])*(y[i] - ro[l][i]); all[0] += double(ro[l][i])*ro[l][i]; }
            for (size_t i = 0; i < re[l].size(); ++i) { bad += memcmp(z + i, &re[l][i], 4) != 0; err[1] += double(z[i] - re[l][i])*(z[i] - re[l][i]); all[1] += double(re[l][i])*re[l][i]; }
        }
        for (int w = 0; w < 2; ++w) for (int t = 0; t < T; ++t) for (int r = 0; r < D; ++r) { const double y = ((float *)o[0].contents)[(size_t(t)*H + (w ? 17 : 0))*D + r], x = want[w][t*D + r]; e64 += (y - x)*(y - x); a64 += x*x; }
        char t[200]; snprintf(t, 200, "different %ld  relative out %.2g state %.2g  against FP64 %.2g", bad, std::sqrt(err[0]/all[0]), std::sqrt(err[1]/all[1]), std::sqrt(e64/a64)); notes[n] = t;
    }
    for (size_t n = 0; n < kinds.size(); ++n) { auto & t = times[n]; if (t.empty()) continue; std::sort(t.begin(), t.end()); printf("%s%-16s %.3f ms (min %.3f)  %s\n", kinds[n].part ? "preparation of " : "", kinds[n].name, t[t.size()/2], t[0], notes[n].c_str()); }
} }
