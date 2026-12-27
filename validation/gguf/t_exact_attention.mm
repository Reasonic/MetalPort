// Exact sparse attention, model-free. Every variant must repeat the reference bit for bit, except the diagnosis ones (marked *).
// t_exact_attention order                 how simd_sum adds, and what single instructions cost
// t_exact_attention KEYS QUERIES name...  times of the named variants, "all" for every one
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static const char * SOURCE = R"MSL(
#include <metal_stdlib>
using namespace metal;
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
#define MAXHALF HALF_MAX
struct Args { int queries, heads, kvheads, n; uint row, kvhead; ulong nb01, nb02; float scale; };
#ifndef TOK
#define TOK 1
#endif
#ifndef HEADS
#define HEADS 8
#endif
#ifndef SLICE
#define SLICE 4
#endif
#ifndef CHAINS
#define CHAINS 4
#endif
#ifndef UNROLL
#define UNROLL 4
#endif
#ifdef NOSUM
#define SUM(x) (x)
#else
#define SUM(x) simd_sum(x)
#endif
constant short Q = HEADS, NSG = CHAINS, PARTS = 8/HEADS;
#ifdef TREE
// Sums of one value per lane for 8 keys at a time, in the order simd_sum uses. Bits of that order: O0..O4.
#endif
// Halving: a lane keeps one of two values and hands the other to the lane across bit B, so both sums finish at once.
template<ushort B, typename V> inline V halve(V a, V b, ushort lane) {
#pragma METAL fp math_mode(safe)
    const V kept = lane & B ? b : a, given = lane & B ? a : b;
    return kept + simd_shuffle_xor(given, B);
}
template<ushort B, typename V> inline V near(V a, V b, ushort lane) {
#pragma METAL fp math_mode(safe)
    const V kept = lane & B ? b : a, given = lane & B ? a : b;
    return kept + quad_shuffle_xor(given, B);
}
inline float finish(float x) {
#pragma METAL fp math_mode(safe)
    x = x + simd_shuffle_xor(x, ushort(4));
    x = x + simd_shuffle_xor(x, ushort(8));
    return x + simd_shuffle_xor(x, ushort(16));
}
inline float quad_total(thread const float * p) {
#pragma METAL fp math_mode(safe)
    const float a = (p[0] + p[1]) + (p[2] + p[3]), b = (p[4] + p[5]) + (p[6] + p[7]);
    return quad_sum(a + b);
}
// q: [token][head][256] FP32 with strides, k and v: [row][kv head][256] halves, idx: [token][n] packed.
kernel void attention(constant Args & a [[buffer(0)]], device const char * q [[buffer(1)]], device const char * k [[buffer(2)]],
        device const char * v [[buffer(3)]], device const int * idx [[buffer(4)]], device float4 * dst [[buffer(5)]],
        threadgroup float * shared [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    // Grid: x = kv head * (8/TOK) + token group within eight, y = eights.
    const ushort chain = sg % NSG, part = (sg / NSG) % PARTS, tok = sg / (NSG*PARTS);
    const int kvh = tg.x / (8/TOK), token = tg.y*8 + (tg.x % (8/TOK))*TOK + tok;
    const bool live_token = token < a.queries;
    if (TOK == 1 && !live_token) return;
    const int head0 = kvh*8 + part*Q;
    q += token*a.nb01 + head0*a.nb02;
    k += kvh*a.kvhead;
    v += kvh*a.kvhead;
    idx += ulong(token)*a.n;
    float S[Q], M[Q];
    FOR_UNROLL (short h = 0; h < Q; ++h) { S[h] = 0; M[h] = -FLT_MAX/2; }
    half4 query[Q][2];
    float4 result[Q][2];
    FOR_UNROLL (short h = 0; h < Q; ++h) FOR_UNROLL (short j = 0; j < 2; ++j) {
        query[h][j] = live_token ? half4(((device const float4 *)(q + h*a.nb02))[lane + j*32]) : half4(0);
        result[h][j] = float4(0);
    }
#ifdef QUADS
    // The queries of this token, once per threadgroup.
    threadgroup half4 * asked = (threadgroup half4 *)(shared + TOK*PARTS*(NSG/2*SLICE)*258 + TOK*PARTS*NSG*(32*(Q/4) + 8)*4) + (tok*PARTS + part)*Q*64;
    if (chain < 4) FOR_UNROLL (short h = 0; h < Q; ++h) if (h % 4 == chain) FOR_UNROLL (short j = 0; j < 2; ++j) asked[h*64 + j*32 + lane] = query[h][j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    for (int block = chain*32; live_token && block < a.n; block += NSG*32) {
        const int entry = idx[block + lane];
        const bool live = entry != -1;
        const int count = simd_sum(int(live));
        if (count == 0) break;
#ifdef SAME
        const uint row = uint(lane) + (uint(entry) & 0u);
#else
        const uint row = uint(entry) & 0xffffu;
#endif
        const float bias = !live ? -MAXHALF : float(as_type<half>(ushort(uint(entry) >> 16)));
        if (simd_max(bias) <= -MAXHALF) continue;
        const uint pos0 = row*a.row;
#ifdef TABLE
#ifdef REUSE
        threadgroup float4 * table = (threadgroup float4 *)shared + sg*(32*(Q/4));
#else
        threadgroup float4 * table = (threadgroup float4 *)(shared + TOK*PARTS*(NSG/2*SLICE)*258) + sg*(32*(Q/4) + 8);
#endif
        threadgroup uint * spots = (threadgroup uint *)(table + 32*(Q/4));
#endif
#ifdef ENTRY4
        uint4 four;
#define SPOT(c) ((c) % 4 ? 0u : ((four = (*(device const packed_uint4 *)(idx + block + (c)) & 0xffffu)*a.row), 0u)) + four[(c) % 4]
#elif defined(SPOTS)
        spots[lane] = pos0;
        simdgroup_barrier(mem_flags::mem_threadgroup);
#define SPOT(c) spots[c]
#else
#define SPOT(c) simd_shuffle(pos0, c)
#endif
        float score[Q] = {};
#ifndef NOSCORE
#if defined(QUADS)
        // A quad holds one key: every lane has a quarter of it, does the first three levels of the sum itself, and the
        // quad finishes. Quad `lane/4` takes keys lane/4 + 8*i, lane%4 keeps the score of round i.
        float found[Q] = {};
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            const short key = lane/4 + 8*i;
            device const half4 * src = (device const half4 *)(k + spots[key < count ? key : 0]) + (lane & 3)*8;
            half4 x[8], y[8];
            FOR_UNROLL (short l = 0; l < 8; ++l) x[l] = src[l];
            FOR_UNROLL (short l = 0; l < 8; ++l) y[l] = src[l + 32];
            FOR_UNROLL (short h = 0; h < Q; ++h) {
                threadgroup const half4 * near = asked + h*64 + (lane & 3)*8;
                float p[8];
                FOR_UNROLL (short l = 0; l < 8; ++l) p[l] = dot(float4(x[l]), float4(near[l])) + dot(float4(y[l]), float4(near[l + 32]));
                const float sum = quad_total(p);
                if ((lane & 3) == i) found[h] = sum;
            }
        }
        // Back to key order: lane n gets the score of key n.
        FOR_UNROLL (short g = 0; g < Q/4; ++g) table[(lane/4 + 8*(lane & 3))*(Q/4) + g] = float4(found[4*g], found[4*g + 1], found[4*g + 2], found[4*g + 3]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < count) FOR_UNROLL (short g = 0; g < Q/4; ++g) { const float4 w = table[lane*(Q/4) + g]; FOR_UNROLL (short u = 0; u < 4; ++u) score[4*g + u] = w[u]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#elif defined(PACK) && PACK >= 2
        // 2: quads as below, then the eight heads by halving. 3: halving from the first level on.
        threadgroup float * cells = (threadgroup float *)table;
        for (short batch = 0; batch < count; batch += 4) {
            float4 part[4][2];   // [key][heads 0-3, 4-7]
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                const short col = batch + c;
                const uint pos = simd_shuffle(pos0, ushort(col < count ? col : 0));
                device const half4 * src = (device const half4 *)(k + pos) + lane;
                const float4 x = float4(src[0]), y = float4(src[32]);
                FOR_UNROLL (short h = 0; h < 8; ++h) part[c][h/4][h%4] = dot(x, float4(query[h][0])) + dot(y, float4(query[h][1]));
            }
            float4 u, w;
#if PACK == 2
            const ushort slot = lane & 3;
            u = select(select(quad_sum(part[0][0]), quad_sum(part[1][0]), slot == 1), select(quad_sum(part[2][0]), quad_sum(part[3][0]), slot == 3), slot >= 2);
            w = select(select(quad_sum(part[0][1]), quad_sum(part[1][1]), slot == 1), select(quad_sum(part[2][1]), quad_sum(part[3][1]), slot == 3), slot >= 2);
#elif PACK == 4
            u = near<2>(near<1>(part[0][0], part[1][0], lane), near<1>(part[2][0], part[3][0], lane), lane);
            w = near<2>(near<1>(part[0][1], part[1][1], lane), near<1>(part[2][1], part[3][1], lane), lane);
#else
            u = halve<2>(halve<1>(part[0][0], part[1][0], lane), halve<1>(part[2][0], part[3][0], lane), lane);
            w = halve<2>(halve<1>(part[0][1], part[1][1], lane), halve<1>(part[2][1], part[3][1], lane), lane);
#endif
            u = halve<4>(u, w, lane);
            const float a0 = halve<8>(u.x, u.z, lane), a1 = halve<8>(u.y, u.w, lane);
            const short head = ((lane >> 2) & 1)*4 + ((lane >> 3) & 1)*2 + (lane >> 4);
            cells[(batch + (lane & 3))*8 + head] = halve<16>(a0, a1, lane);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < count) FOR_UNROLL (short g = 0; g < Q/4; ++g) { const float4 w = table[lane*(Q/4) + g]; FOR_UNROLL (short u = 0; u < 4; ++u) score[4*g + u] = w[u]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#elif defined(PACK) && defined(NEXT)
        const ushort slot = lane & 3;
        half4 ahead[4][2];
#define FETCH(from) FOR_UNROLL (short c = 0; c < 4; ++c) { const short col = (from) + c; device const half4 * src = (device const half4 *)(k + simd_shuffle(pos0, ushort(col < count ? col : 0))) + lane; ahead[c][0] = src[0]; ahead[c][1] = src[32]; }
        FETCH(0)
        for (short batch = 0; batch < count; batch += 4) {
            float4 part[Q];
            half4 now[4][2];
            FOR_UNROLL (short c = 0; c < 4; ++c) FOR_UNROLL (short j = 0; j < 2; ++j) now[c][j] = ahead[c][j];
            FETCH(batch + 4)
            FOR_UNROLL (short c = 0; c < 4; ++c) FOR_UNROLL (short h = 0; h < Q; ++h)
                part[h][c] = quad_sum(dot(float4(now[c][0]), float4(query[h][0])) + dot(float4(now[c][1]), float4(query[h][1])));
            float sum[Q];
            FOR_UNROLL (short h = 0; h < Q; ++h) sum[h] = finish(select(select(part[h].x, part[h].y, slot == 1), select(part[h].z, part[h].w, slot == 3), slot >= 2));
            if (lane < 4) FOR_UNROLL (short g = 0; g < Q/4; ++g) table[(batch + lane)*(Q/4) + g] = float4(sum[4*g], sum[4*g + 1], sum[4*g + 2], sum[4*g + 3]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < count) FOR_UNROLL (short g = 0; g < Q/4; ++g) { const float4 w = table[lane*(Q/4) + g]; FOR_UNROLL (short u = 0; u < 4; ++u) score[4*g + u] = w[u]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#elif defined(PACK)
        // Four keys: each quad adds its part of every key, then lane j of a quad keeps key j and three exchanges finish all four at once.
        const ushort slot = lane & 3;
        for (short batch = 0; batch < count; batch += 4) {
            float4 part[Q];
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                const short col = batch + c;
                const uint pos = simd_shuffle(pos0, ushort(col < count ? col : 0));
                device const half4 * src = (device const half4 *)(k + pos) + lane;
                const float4 x = float4(src[0]), y = float4(src[32]);
                FOR_UNROLL (short h = 0; h < Q; ++h) part[h][c] = quad_sum(dot(x, float4(query[h][0])) + dot(y, float4(query[h][1])));
            }
            float sum[Q];
            FOR_UNROLL (short h = 0; h < Q; ++h) sum[h] = finish(select(select(part[h].x, part[h].y, slot == 1), select(part[h].z, part[h].w, slot == 3), slot >= 2));
            if (lane < 4) FOR_UNROLL (short g = 0; g < Q/4; ++g) table[(batch + lane)*(Q/4) + g] = float4(sum[4*g], sum[4*g + 1], sum[4*g + 2], sum[4*g + 3]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < count) FOR_UNROLL (short g = 0; g < Q/4; ++g) { const float4 w = table[lane*(Q/4) + g]; FOR_UNROLL (short u = 0; u < 4; ++u) score[4*g + u] = w[u]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#elif defined(PUT) && defined(NEXT)
        {
        device const half4 * src = (device const half4 *)(k + simd_shuffle(pos0, 0)) + lane;
        half4 na = src[0], nb = src[32];
        _Pragma("clang loop unroll_count(UNROLL)")
        for (short col = 0; col < count; ++col) {
            const float4 x = float4(na), y = float4(nb);
            src = (device const half4 *)(k + simd_shuffle(pos0, ushort(min(int(col) + 1, int(count) - 1)))) + lane;
            na = src[0]; nb = src[32];
            float sum[Q];
            FOR_UNROLL (short h = 0; h < Q; ++h) sum[h] = SUM(dot(x, float4(query[h][0])) + dot(y, float4(query[h][1])));
            if (lane == 0) FOR_UNROLL (short g = 0; g < Q/4; ++g) table[col*(Q/4) + g] = float4(sum[4*g], sum[4*g + 1], sum[4*g + 2], sum[4*g + 3]);
        }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < count) FOR_UNROLL (short g = 0; g < Q/4; ++g) { const float4 w = table[lane*(Q/4) + g]; FOR_UNROLL (short u = 0; u < 4; ++u) score[4*g + u] = w[u]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#elif defined(PUT)
        _Pragma("clang loop unroll_count(UNROLL)")
        for (short col = 0; col < count; ++col) {
            const uint pos = SPOT(col);
            device const half4 * src = (device const half4 *)(k + pos) + lane;
            const float4 x = float4(src[0]), y = float4(src[32]);
            float sum[Q];
            FOR_UNROLL (short h = 0; h < Q; ++h) sum[h] = SUM(dot(x, float4(query[h][0])) + dot(y, float4(query[h][1])));
            if (lane == 0) FOR_UNROLL (short g = 0; g < Q/4; ++g) table[col*(Q/4) + g] = float4(sum[4*g], sum[4*g + 1], sum[4*g + 2], sum[4*g + 3]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < count) FOR_UNROLL (short g = 0; g < Q/4; ++g) { const float4 w = table[lane*(Q/4) + g]; FOR_UNROLL (short u = 0; u < 4; ++u) score[4*g + u] = w[u]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#elif defined(TREE)
        // Eight keys at a time. Every lane has its own part of all eight sums; three exchanges leave each lane with one
        // key, half of the partner's work each time, and two more finish the sum.
        FOR_UNROLL (short batch = 0; batch < 4; ++batch) {
            if (batch*8 >= count) break;
            float p[8][Q];
            FOR_UNROLL (short c = 0; c < 8; ++c) {
                const short col = batch*8 + c;
                const uint pos = simd_shuffle(pos0, col < count ? col : 0);
                device const half4 * src = (device const half4 *)(k + pos) + lane;
                const float4 x = float4(src[0]), y = float4(src[32]);
                FOR_UNROLL (short h = 0; h < Q; ++h) p[c][h] = dot(x, float4(query[h][0])) + dot(y, float4(query[h][1]));
            }
            const bool b0 = lane & O0, b1 = lane & O1, b2 = lane & O2;
            FOR_UNROLL (short h = 0; h < Q; ++h) {
                float4 lo = float4(p[0][h], p[1][h], p[2][h], p[3][h]), hi = float4(p[4][h], p[5][h], p[6][h], p[7][h]);
                const float4 r = select(lo, hi, b0) + simd_shuffle(select(hi, lo, b0), ushort(lane ^ O0));
                const float2 s = select(r.xy, r.zw, b1) + simd_shuffle(select(r.zw, r.xy, b1), ushort(lane ^ O1));
                float t = select(s.x, s.y, b2) + simd_shuffle(select(s.y, s.x, b2), ushort(lane ^ O2));
                t += simd_shuffle(t, ushort(lane ^ O3));
                t += simd_shuffle(t, ushort(lane ^ O4));
                // Lane `batch*8 + key` wants the sum of key: fetch it from a lane that holds that key.
                const ushort key = lane & 7;
                const ushort from = (key & 4 ? O0 : 0) | (key & 2 ? O1 : 0) | (key & 1 ? O2 : 0);
                const float got = simd_shuffle(t, from);
                if (lane/8 == batch && lane < count) score[h] = got;
            }
        }
#else
        _Pragma("clang loop unroll_count(UNROLL)")
        for (short col = 0; col < count; ++col) {
            const uint pos = SPOT(col);
            device const half4 * src = (device const half4 *)(k + pos) + lane;
            const float4 x = float4(src[0]), y = float4(src[32]);
            FOR_UNROLL (short h = 0; h < Q; ++h) {
#ifdef NOSUM
                const float sum = dot(x, float4(query[h][0])) + dot(y, float4(query[h][1]));
#else
                const float sum = simd_sum(dot(x, float4(query[h][0])) + dot(y, float4(query[h][1])));
#endif
                if (col == lane) score[h] = sum;
            }
        }
#endif
#endif
        float prob[Q];
        FOR_UNROLL (short h = 0; h < Q; ++h) {
            const float x = fma(score[h], a.scale, bias);
            const float prev = M[h];
            M[h] = simd_max(max(prev, x));
            const float scale = exp(prev - M[h]);
            prob[h] = exp(x - M[h]);
            S[h] = S[h]*scale + simd_sum(prob[h]);
            FOR_UNROLL (short j = 0; j < 2; ++j) result[h][j] = fma(result[h][j], float4(scale), float4(0));
        }
#ifndef NOBLEND
        float4 values[Q][2] = {};
#if defined(TABLE) && defined(BLENDNEXT)
        FOR_UNROLL (short g = 0; g < Q/4; ++g) table[lane*(Q/4) + g] = float4(prob[4*g], prob[4*g + 1], prob[4*g + 2], prob[4*g + 3]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
        device const half4 * src = (device const half4 *)(v + simd_shuffle(pos0, 0)) + lane;
        half4 na = src[0], nb = src[32];
        _Pragma("clang loop unroll_count(UNROLL)")
        for (short col = 0; col < count; ++col) {
            const float4 x = float4(na), y = float4(nb);
            src = (device const half4 *)(v + simd_shuffle(pos0, ushort(min(int(col) + 1, int(count) - 1)))) + lane;
            na = src[0]; nb = src[32];
            FOR_UNROLL (short g = 0; g < Q/4; ++g) {
                const float4 w = table[col*(Q/4) + g];
                FOR_UNROLL (short u = 0; u < 4; ++u) { values[4*g + u][0] += x*w[u]; values[4*g + u][1] += y*w[u]; }
            }
        }
        }
#elif defined(TABLE)
        // The weights go through threadgroup memory: one load brings four heads, a shuffle brings one.
        FOR_UNROLL (short g = 0; g < Q/4; ++g) table[lane*(Q/4) + g] = float4(prob[4*g], prob[4*g + 1], prob[4*g + 2], prob[4*g + 3]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll_count(UNROLL)")
        for (short col = 0; col < count; ++col) {
#ifdef ENTRY
            const uint pos = (uint(idx[block + col]) & 0xffffu)*a.row;
#else
            const uint pos = SPOT(col);
#endif
            device const half4 * src = (device const half4 *)(v + pos) + lane;
            const float4 x = float4(src[0]), y = float4(src[32]);
            FOR_UNROLL (short g = 0; g < Q/4; ++g) {
                const float4 w = table[col*(Q/4) + g];
                FOR_UNROLL (short u = 0; u < 4; ++u) { values[4*g + u][0] += x*w[u]; values[4*g + u][1] += y*w[u]; }
            }
        }
#elif defined(QUAD)
        // One shuffle spreads the weights of four keys over a quad, then they are passed around inside it.
        FOR_UNROLL (short batch = 0; batch < 8; ++batch) {
            if (batch*4 >= count) break;
            float near[Q];
            FOR_UNROLL (short h = 0; h < Q; ++h) near[h] = simd_shuffle(prob[h], ushort(batch*4 + (lane & 3)));
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                const short col = batch*4 + c;
                if (col < count) {
                const uint pos = simd_shuffle(pos0, col);
                device const half4 * src = (device const half4 *)(v + pos) + lane;
                const float4 x = float4(src[0]), y = float4(src[32]);
                FOR_UNROLL (short h = 0; h < Q; ++h) {
                    const float w = quad_broadcast(near[h], ushort(c));
                    values[h][0] += x*w; values[h][1] += y*w;
                }
                }
            }
        }
#elif defined(BROAD)
        FOR_UNROLL (short col = 0; col < 32; ++col) if (col < count) {
            const uint pos = simd_broadcast(pos0, ushort(col));
            device const half4 * src = (device const half4 *)(v + pos) + lane;
            const float4 x = float4(src[0]), y = float4(src[32]);
            FOR_UNROLL (short h = 0; h < Q; ++h) {
                const float w = simd_broadcast(prob[h], ushort(col));
                values[h][0] += x*w; values[h][1] += y*w;
            }
        }
#else
        _Pragma("clang loop unroll_count(UNROLL)")
        for (short col = 0; col < count; ++col) {
            const uint pos = simd_shuffle(pos0, col);
            device const half4 * src = (device const half4 *)(v + pos) + lane;
            const float4 x = float4(src[0]), y = float4(src[32]);
            FOR_UNROLL (short h = 0; h < Q; ++h) {
                const float w = simd_shuffle(prob[h], col);
                values[h][0] += x*w;
                values[h][1] += y*w;
            }
        }
#endif
        FOR_UNROLL (short h = 0; h < Q; ++h) FOR_UNROLL (short j = 0; j < 2; ++j) result[h][j] += values[h][j];
#else
        FOR_UNROLL (short h = 0; h < Q; ++h) FOR_UNROLL (short j = 0; j < 2; ++j) result[h][j] += float4(prob[h]);
#endif
    }
#ifdef REUSE
    threadgroup_barrier(mem_flags::mem_threadgroup);   // the tables lie where the merge writes
#endif
    // Merge the chains, SLICE heads at a time.
    const int room = NSG/2*SLICE;
    threadgroup float * stats = shared + (tok*PARTS + part)*(2*room + 256*room);
    threadgroup float4 * parts = (threadgroup float4 *)(stats + 2*room);
    for (short r = NSG/2; r > 0; r >>= 1) FOR_UNROLL (short offset = 0; offset < Q; offset += SLICE) {
        if (chain >= r && chain < 2*r) FOR_UNROLL (short u = 0; u < SLICE; ++u) {
            const int h = offset + u, slot = (chain - r)*SLICE + u;
            if (lane == 0) { stats[2*slot] = M[h]; stats[2*slot + 1] = S[h]; }
            FOR_UNROLL (short j = 0; j < 2; ++j) parts[slot*64 + j*32 + lane] = result[h][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (chain < r) FOR_UNROLL (short u = 0; u < SLICE; ++u) {
            const int h = offset + u, slot = chain*SLICE + u;
            const float other = stats[2*slot], next = max(M[h], other), x = exp(M[h] - next), y = exp(other - next);
            S[h] = S[h]*x + stats[2*slot + 1]*y;
            M[h] = next;
            FOR_UNROLL (short j = 0; j < 2; ++j) result[h][j] = result[h][j]*x + parts[slot*64 + j*32 + lane]*y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (chain == 0 && live_token) FOR_UNROLL (short h = 0; h < Q; ++h) {
        const ulong row = ulong(token)*a.heads + head0 + h;
        const float scale = S[h] == 0.0f ? 0.0f : 1.0f/S[h];
        FOR_UNROLL (short j = 0; j < 2; ++j) dst[row*64 + j*32 + lane] = result[h][j]*scale;
    }
}
)MSL";
static const char * SMALL = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void sums(device const float * x [[buffer(0)]], device float * y [[buffer(1)]], uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const float s = simd_sum(x[g*32 + lane]);
    if (lane == 0) y[g] = s;
}
#define BENCH(name, op) kernel void name(device float * y [[buffer(1)]], uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) { \
    float8_ v; for (int i = 0; i < 8; ++i) v.a[i] = float(lane + i + g)*1e-3f; \
    for (int n = 0; n < 512; ++n) { _Pragma("clang loop unroll(full)") for (int i = 0; i < 8; ++i) { float z = v.a[i]; op; v.a[i] = z; } } \
    float t = 0; for (int i = 0; i < 8; ++i) t += v.a[i]; if (t == 1.2345f) y[g] = t; }
struct float8_ { float a[8]; };
BENCH(base, z = fma(z, v.a[(i + 3) & 7], 0.01f))
BENCH(two, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = fma(z, v.a[(i + 5) & 7], 0.02f))
BENCH(sum, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_sum(z))
BENCH(shuffle, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_shuffle(z, ushort(n & 31)))
BENCH(swap, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_shuffle(z, ushort(lane ^ 8)))
BENCH(choose, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = lane & 4 ? z : v.a[(i + 1) & 7])
BENCH(x1, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_shuffle(z, ushort(lane ^ 1)))
BENCH(xc1, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_shuffle_xor(z, ushort(1)))
BENCH(xc16, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_shuffle_xor(z, ushort(16)))
BENCH(xq1, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = quad_shuffle_xor(z, ushort(1)))
BENCH(down, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_shuffle_down(z, ushort(16)))
BENCH(rot, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_shuffle_rotate_down(z, ushort(1)))
BENCH(fixed, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_shuffle(z + lane*1e-6f, ushort(i*3)))
BENCH(psum, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_prefix_exclusive_sum(z))
BENCH(broad, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_broadcast(z, ushort(i)))
BENCH(qbroad, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = quad_broadcast(z, ushort(i & 3)))
BENCH(qsum, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = quad_sum(z))
BENCH(qswap, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = quad_shuffle(z, ushort(lane & 3) ^ ushort(2)))
BENCH(halves, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_shuffle(half(z), ushort(n & 31)))
BENCH(pair, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_shuffle(as_type<half2>(z), ushort(n & 31)).x)
BENCH(top, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = simd_max(z))
BENCH(expo, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = exp(z))
kernel void local4(device float * y [[buffer(1)]], threadgroup float4 * t [[threadgroup(0)]], uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    for (int i = 0; i < 4; ++i) t[lane*4 + i] = float4(lane + i)*1e-6f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 v[2] = {float4(g), float4(1)};
    for (int n = 0; n < 512; ++n) { _Pragma("clang loop unroll(full)") for (int i = 0; i < 2; ++i) v[i] = fma(v[i], 0.99f, t[(n*2 + i) & 511]); }
    const float4 s = v[0] + v[1]; if (s.x + s.y + s.z + s.w == 1.2345f) y[g] = s.x;
}
BENCH(pick, z = fma(z, v.a[(i + 3) & 7], 0.01f); z = lane == (n & 31) ? z : v.a[(i + 1) & 7])
)MSL";
struct Args { int queries, heads, kvheads, n; uint32_t row, kvhead; uint64_t nb01, nb02; float scale; };
static id<MTLComputePipelineState> pipe(id<MTLDevice> dev, NSString * text, NSDictionary * macros, NSString * name) {
    auto * opt = [MTLCompileOptions new]; opt.preprocessorMacros = macros; NSError * e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:text options:opt error:&e];
    if (!lib) { fprintf(stderr, "%s\n", e.localizedDescription.UTF8String); return nil; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
    if (!p) fprintf(stderr, "%s\n", e.localizedDescription.UTF8String);
    return p;
}
int main(int argc, char ** argv) { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (!strcmp(argv[1], "order")) {
        const int N = 4096; std::mt19937 rng(3); std::normal_distribution<float> normal;
        id<MTLBuffer> x = [dev newBufferWithLength:N*128 options:0], y = [dev newBufferWithLength:1 << 22 options:0];
        for (int i = 0; i < N*32; ++i) ((float *)x.contents)[i] = normal(rng)*std::exp(2*normal(rng));
        auto run = [&](NSString * name, int groups, int threads) { auto p = pipe(dev, @(SMALL), @{}, name); double best = 1e9;
            for (int i = 0; i < 5; ++i) { auto cb = [queue commandBuffer]; auto c = [cb computeCommandEncoder]; [c setComputePipelineState:p]; [c setBuffer:x offset:0 atIndex:0]; [c setBuffer:y offset:0 atIndex:1]; [c setThreadgroupMemoryLength:8192 atIndex:0];
                [c dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)]; [c endEncoding]; [cb commit]; [cb waitUntilCompleted]; best = std::min(best, 1000*(cb.GPUEndTime - cb.GPUStartTime)); }
            return best; };
        run(@"sums", N, 32);
        const float * in = (float *)x.contents, * out = (float *)y.contents;
        auto tree = [&](const float * v, const int * bits) { float z[32]; memcpy(z, v, 128); for (int l = 0; l < 5; ++l) { float w[32]; for (int i = 0; i < 32; ++i) w[i] = z[i] + z[i ^ (1 << bits[l])]; memcpy(z, w, 128); } return z[0]; };
        int order[5] = {0, 1, 2, 3, 4};
        do { int same = 0; for (int g = 0; g < N; ++g) { const float s = tree(in + g*32, order); same += !memcmp(&s, out + g, 4); } if (same > N/2) printf("order %d%d%d%d%d same %d of %d\n", order[0], order[1], order[2], order[3], order[4], same, N); } while (std::next_permutation(order, order + 5));
        int line = 0, exact = 0; for (int g = 0; g < N; ++g) { float s = 0; double d = 0; for (int i = 0; i < 32; ++i) { s += in[g*32 + i]; d += in[g*32 + i]; } line += s == out[g]; exact += float(d) == out[g]; }
        printf("one after another %d, rounded once %d of %d\n", line, exact, N);
        for (NSString * n in @[@"base", @"two", @"sum", @"shuffle", @"swap", @"x1", @"xc1", @"xc16", @"xq1", @"down", @"rot", @"fixed", @"broad", @"qbroad", @"qsum", @"choose"]) printf("%-8s %.3f ms\n", n.UTF8String, run(n, 5120, 128));
        return 0;
    }
    const int K = atoi(argv[1]), T = atoi(argv[2]), D = 256, KV = 2, H = 16, CAP = 2051, N = 2080;
    std::map<std::string, NSDictionary *> all = {
        {"base", @{}}, {"same*", @{@"SAME": @1}}, {"nosum*", @{@"NOSUM": @1}}, {"noscore*", @{@"NOSCORE": @1}}, {"noblend*", @{@"NOBLEND": @1}},
        {"samenosum*", @{@"SAME": @1, @"NOSUM": @1}},
        {"tok2", @{@"TOK": @2}}, {"tok4", @{@"TOK": @4, @"SLICE": @2}}, {"half", @{@"HEADS": @4}}, {"half2", @{@"HEADS": @4, @"TOK": @2, @"SLICE": @2}},
        {"quarter", @{@"HEADS": @2, @"SLICE": @2}}, {"unroll1", @{@"UNROLL": @1}}, {"unroll8", @{@"UNROLL": @8}}, {"unroll2", @{@"UNROLL": @2}},
        {"table", @{@"TABLE": @1}}, {"tableentry", @{@"TABLE": @1, @"ENTRY": @1}}, {"table8", @{@"TABLE": @1, @"UNROLL": @8}}, {"table1", @{@"TABLE": @1, @"UNROLL": @1}},
        {"spots", @{@"TABLE": @1, @"SPOTS": @1}}, {"put", @{@"TABLE": @1, @"PUT": @1}}, {"putspots", @{@"TABLE": @1, @"SPOTS": @1, @"PUT": @1}}, {"quads", @{@"TABLE": @1, @"SPOTS": @1, @"QUADS": @1}},
        {"reuse", @{@"TABLE": @1, @"PUT": @1, @"REUSE": @1}}, {"reuse2", @{@"TABLE": @1, @"PUT": @1, @"REUSE": @1, @"SLICE": @2}}, {"entry4", @{@"TABLE": @1, @"PUT": @1, @"ENTRY4": @1}},
        {"put1", @{@"TABLE": @1, @"PUT": @1, @"UNROLL": @1}}, {"put8", @{@"TABLE": @1, @"PUT": @1, @"UNROLL": @8}}, {"putTok2", @{@"TABLE": @1, @"PUT": @1, @"REUSE": @1, @"TOK": @2}}, {"put16", @{@"TABLE": @1, @"PUT": @1, @"UNROLL": @16}},
        {"putnosum*", @{@"TABLE": @1, @"PUT": @1, @"NOSUM": @1}}, {"putsame*", @{@"TABLE": @1, @"PUT": @1, @"SAME": @1}},
        {"pack", @{@"TABLE": @1, @"PACK": @1}}, {"next", @{@"TABLE": @1, @"PUT": @1, @"NEXT": @1}},
        {"halve", @{@"TABLE": @1, @"PACK": @2}}, {"halveAll", @{@"TABLE": @1, @"PACK": @3}}, {"allBlend", @{@"TABLE": @1, @"PACK": @3, @"BLENDNEXT": @1}}, {"nearBlend", @{@"TABLE": @1, @"PACK": @4, @"BLENDNEXT": @1}}, {"halveBlend", @{@"TABLE": @1, @"PACK": @2, @"BLENDNEXT": @1}},
        {"packNext", @{@"TABLE": @1, @"PACK": @1, @"NEXT": @1}}, {"packBlend", @{@"TABLE": @1, @"PACK": @1, @"BLENDNEXT": @1}}, {"packBoth", @{@"TABLE": @1, @"PACK": @1, @"NEXT": @1, @"BLENDNEXT": @1}},
        {"packTok2", @{@"TABLE": @1, @"PACK": @1, @"TOK": @2}}, {"pack1", @{@"TABLE": @1, @"PACK": @1, @"UNROLL": @1}}, {"pack8", @{@"TABLE": @1, @"PACK": @1, @"UNROLL": @8}},
        {"quadsTok2", @{@"TABLE": @1, @"SPOTS": @1, @"QUADS": @1, @"TOK": @2, @"SLICE": @2}},
        {"quad", @{@"QUAD": @1}}, {"broad", @{@"BROAD": @1}}, {"tableTok2", @{@"TABLE": @1, @"TOK": @2, @"SLICE": @2}}, {"tableHalf", @{@"TABLE": @1, @"HEADS": @4}},
    };
    if (const char * o = getenv("ORDER")) for (auto base : {std::string("base"), std::string("tok2"), std::string("half"), std::string("half2")}) {
        NSMutableDictionary * d = [all[base] mutableCopy]; d[@"TREE"] = @1; for (int i = 0; i < 5; ++i) d[[NSString stringWithFormat:@"O%d", i]] = @(1 << (o[i] - '0')); all[base + "tree"] = d; }
    std::vector<std::string> names = {"base"};
    for (int i = 3; i < argc; ++i) { if (!strcmp(argv[i], "all")) { for (auto & x : all) if (x.first != "base") names.push_back(x.first); } else if (all.count(argv[i])) names.push_back(argv[i]); }
    std::mt19937 rng(5); std::normal_distribution<float> normal;
    auto buffer = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    id<MTLBuffer> q = buffer(size_t(T)*H*D*4), k = buffer(size_t(K)*KV*D*2), v = buffer(size_t(K)*KV*D*2), idx = buffer(size_t(T)*N*4), out = buffer(size_t(T)*H*D*4);
    for (size_t i = 0; i < size_t(T)*H*D; ++i) ((float *)q.contents)[i] = normal(rng);
    for (auto b : {k, v}) for (size_t i = 0; i < size_t(K)*KV*D; ++i) ((__fp16 *)b.contents)[i] = normal(rng);
    const int blocks = K/4; std::vector<float> liked(blocks); std::vector<std::pair<float, int>> rank(blocks); for (auto & f : liked) f = normal(rng);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < blocks; ++b) rank[b] = {liked[b] + normal(rng), b};
        const int take = std::min(blocks, CAP/4); std::vector<int> rows; if (take < blocks) std::nth_element(rank.begin(), rank.begin() + take - 1, rank.end(), std::greater<>());
        for (int i = 0; i < take; ++i) for (int j = 0; j < 4; ++j) rows.push_back(rank[i].second*4 + j);
        std::sort(rows.begin(), rows.end());
        int * p = (int *)idx.contents + size_t(t)*N; for (int i = 0; i < N; ++i) p[i] = i < (int)rows.size() ? rows[i] : -1;
    }
    std::vector<id<MTLComputePipelineState>> ps; for (auto & n : names) ps.push_back(pipe(dev, @(SOURCE), all[n], @"attention"));
    std::vector<std::vector<double>> times(names.size()); std::vector<float> ref; std::vector<size_t> bad(names.size());
    Args a{T, H, KV, N, uint32_t(KV*D*2), uint32_t(D*2), uint64_t(H)*D*4, uint64_t(D)*4, 1/16.f};
    for (int round = -1; round < 5; ++round) for (size_t j = 0; j < names.size(); ++j) {
        const size_t n = round < 0 ? j : (j + round)%names.size(); if (!ps[n]) continue;
        auto get = [&](NSString * m, int d) { id x = all[names[n]][m]; return x ? [x intValue] : d; };
        const int tok = get(@"TOK", 1), heads = get(@"HEADS", 8), slice = get(@"SLICE", 4), chains = get(@"CHAINS", 4), groups = tok*chains*8/heads;
        const int mem = tok*8/heads*258*chains/2*slice*4 + (get(@"TABLE", 0) ? get(@"REUSE", 0) ? std::max(0, groups*32*heads*4 - tok*8/heads*258*chains/2*slice*4) : groups*(32*heads + 32)*4 : 0) + (get(@"QUADS", 0) ? tok*8*512 : 0);
        if (round < 0) { memset(out.contents, 0, out.length); if (groups*32 > (int)ps[n].maxTotalThreadsPerThreadgroup || mem > (int)dev.maxThreadgroupMemoryLength) { printf("%s skipped, %d threads allowed, %d bytes\n", names[n].c_str(), (int)ps[n].maxTotalThreadsPerThreadgroup, mem); ps[n] = nil; continue; } }
        auto cb = [queue commandBuffer]; auto c = [cb computeCommandEncoder]; [c setComputePipelineState:ps[n]]; [c setBytes:&a length:sizeof a atIndex:0]; [c setThreadgroupMemoryLength:(mem + 15)/16*16 atIndex:0];
        int at = 1; for (auto b : {q, k, v, idx, out}) [c setBuffer:b offset:0 atIndex:at++];
        [c dispatchThreadgroups:MTLSizeMake(KV*8/tok, (T + 7)/8, 1) threadsPerThreadgroup:MTLSizeMake(32*groups, 1, 1)]; [c endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { printf("%s failed %s\n", names[n].c_str(), cb.error.localizedDescription.UTF8String); ps[n] = nil; continue; }
        if (round >= 0) { times[n].push_back(1000*(cb.GPUEndTime - cb.GPUStartTime)); continue; }
        const float * y = (float *)out.contents; const size_t count = size_t(T)*H*D; if (!n) ref.assign(y, y + count);
        for (size_t i = 0; i < count; ++i) bad[n] += memcmp(y + i, &ref[i], 4) != 0 || !std::isfinite(y[i]);
    }
    printf("%d queries, %d keys\n", T, K);
    for (size_t n = 0; n < names.size(); ++n) { auto & t = times[n]; if (t.empty()) continue; std::sort(t.begin(), t.end()); printf("%-12s %.3f ms (min %.3f)  different %zu\n", names[n].c_str(), t[t.size()/2], t[0], bad[n]); }
} }
