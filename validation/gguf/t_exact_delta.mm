// Exact gated delta net, model-free. Every variant must repeat the reference bit for bit, except the diagnosis ones (marked *).
// The reference spreads each 128-wide row over 32 lanes and adds with simd_sum: ((lane 0 + lane 1) + (2 + 3)) + ..., rounded at every level
// (run 133822). A lane that holds several neighbouring leaves can do the first levels itself, with plain additions.
// t_exact_delta TOKENS name...   or all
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
struct Args { int T, H, KH, nk, nv; };
constant int D = 128;
kernel void ref(constant Args & a [[buffer(0)]], device const float * q [[buffer(1)]], device const float * k [[buffer(2)]], device const float * v [[buffer(3)]],
        device const float * g [[buffer(4)]], device const float * b [[buffer(5)]], device const float * s [[buffer(6)]], device float * dst [[buffer(7)]], device float * end [[buffer(8)]],
        uint3 tg [[threadgroup_position_in_grid]], uint3 tp [[thread_position_in_threadgroup]]) {
    constexpr int rows = 4, groups = 4;
    const uint tx = tp.x, row = (tg.x*groups + tp.y)*rows, head = tg.y, state = (head*D + row)*D + tx*4;
    const float scale = 1.0f/sqrt((float)D);
    device const float * query = q + (head%a.KH)*D + tx*4, * key = k + (head%a.KH)*D + tx*4, * val = v + head*D + row;
    device float * y = dst + head*D + row;
    float4 acc[rows];
    FOR_UNROLL (short r = 0; r < rows; ++r) acc[r] = *(device const packed_float4 *)(s + state + r*D);
    float next_decay = exp(g[head]), next_beta = b[head];
    for (int t = 0; t < a.T; ++t) {
        const float decay = next_decay, beta = next_beta;
        if (t + 1 < a.T) { const uint p = head + (t + 1)*a.H; next_decay = exp(g[p]); next_beta = b[p]; }
        const float4 kt = *(device const packed_float4 *)(key + t*a.nk), qt = *(device const packed_float4 *)(query + t*a.nk);
        FOR_UNROLL (short r = 0; r < rows; ++r) {
            acc[r] *= decay;
            float proj = 0;
            FOR_UNROLL (short j = 0; j < 4; ++j) proj += acc[r][j]*kt[j];
            const float residual = (val[t*a.nv + r] - simd_sum(proj))*beta;
            acc[r] += kt*residual;
            float score = 0;
            FOR_UNROLL (short j = 0; j < 4; ++j) score += acc[r][j]*qt[j];
            score = simd_sum(score);
            if (tx == 0) y[t*a.H*D + r] = score*scale;
        }
    }
    FOR_UNROLL (short r = 0; r < rows; ++r) *(device packed_float4 *)(end + state + r*D) = acc[r];
}
#ifndef L
#define L 8
#endif
#ifndef RW
#define RW 4
#endif
#ifndef NSG
#define NSG 2
#endif
constant int N = 32/L;       // leaves of four values per lane
inline float leaf(float4 a, float4 x) { return fma(a.w, x.w, fma(a.z, x.z, fma(a.y, x.y, a.x*x.x))); }
inline float total(thread const float * p, ushort lane) {
#pragma METAL fp math_mode(safe)
    float z[N];
    FOR_UNROLL (short i = 0; i < N; ++i) z[i] = p[i];
    FOR_UNROLL (short n = N/2; n > 0; n /= 2) FOR_UNROLL (short i = 0; i < n; ++i) z[i] = z[2*i] + z[2*i + 1];
    float x = quad_sum(z[0]);
    if (L >= 8) x = x + simd_shuffle_xor(x, ushort(4));
    if (L >= 16) x = x + simd_shuffle_xor(x, ushort(8));
    if (L >= 32) x = x + simd_shuffle_xor(x, ushort(16));
    return x;
}
inline float halve(float a, float b, ushort lane, ushort bit) {
#pragma METAL fp math_mode(safe)
    const bool up = lane & bit;
    return select(a, b, up) + simd_shuffle_xor(select(b, a, up), bit);
}
inline float2 halve(float2 a, float2 b, ushort lane, ushort bit) {
#pragma METAL fp math_mode(safe)
    const bool up = lane & bit;
    return select(a, b, up) + simd_shuffle_xor(select(b, a, up), bit);
}
// Eight sums at once: lane j of every eight gets the sum of p[j].
inline float eight(thread const float * p, ushort lane) {
#pragma METAL fp math_mode(safe)
    const float2 a = halve(halve(float2(p[0], p[4]), float2(p[1], p[5]), lane, 1), halve(float2(p[2], p[6]), float2(p[3], p[7]), lane, 1), lane, 2);
    float x = halve(a.x, a.y, lane, 4);
    x = x + simd_shuffle_xor(x, ushort(8));
    return x + simd_shuffle_xor(x, ushort(16));
}
inline float finish(float x) {
#pragma METAL fp math_mode(safe)
    x = x + simd_shuffle_xor(x, ushort(4));
    x = x + simd_shuffle_xor(x, ushort(8));
    return x + simd_shuffle_xor(x, ushort(16));
}
// The reference layout, with inputs loaded one step ahead (NEXT) and four rows added at once (PACK).
kernel void ahead(constant Args & a [[buffer(0)]], device const float * q [[buffer(1)]], device const float * k [[buffer(2)]], device const float * v [[buffer(3)]],
        device const float * g [[buffer(4)]], device const float * b [[buffer(5)]], device const float * s [[buffer(6)]], device float * dst [[buffer(7)]], device float * end [[buffer(8)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = (tg.x*NSG + sg)*RW, head = tg.y, state = (head*D + row)*D + lane*4;
    const float scale = 1.0f/sqrt((float)D);
    device const float * query = q + (head%a.KH)*D + lane*4, * key = k + (head%a.KH)*D + lane*4, * val = v + head*D + row;
    device float * y = dst + head*D + row;
    const ushort slot = lane & 3;
    float4 acc[RW];
    FOR_UNROLL (short r = 0; r < RW; ++r) acc[r] = *(device const packed_float4 *)(s + state + r*D);
    float next_decay = exp(g[head]), next_beta = b[head];
    float4 nk = *(device const packed_float4 *)key, nq = *(device const packed_float4 *)query;
    float nv[RW]; FOR_UNROLL (short r = 0; r < RW; ++r) nv[r] = val[r];
    for (int t = 0; t < a.T; ++t) {
        const float decay = next_decay, beta = next_beta;
        const float4 kt = nk, qt = nq;
        float value[RW]; FOR_UNROLL (short r = 0; r < RW; ++r) value[r] = nv[r];
        if (t + 1 < a.T) {
            const uint p = head + (t + 1)*a.H; next_decay = exp(g[p]); next_beta = b[p];
            nk = *(device const packed_float4 *)(key + (t + 1)*a.nk); nq = *(device const packed_float4 *)(query + (t + 1)*a.nk);
            FOR_UNROLL (short r = 0; r < RW; ++r) nv[r] = val[(t + 1)*a.nv + r];
        }
#if defined(PACK) && PACK == 2
        FOR_UNROLL (short f = 0; f < RW; f += 8) {
            float part[8];
            FOR_UNROLL (short r = 0; r < 8; ++r) { acc[f + r] *= decay; part[r] = leaf(acc[f + r], kt); }
            const float one = eight(part, lane), far = simd_shuffle_xor(one, ushort(4));
            const bool up = lane & 4;
            const float low = select(one, far, up), high = select(far, one, up);
            FOR_UNROLL (short r = 0; r < 8; ++r) {
                const float residual = (value[f + r] - quad_broadcast(r < 4 ? low : high, ushort(r & 3)))*beta;
                acc[f + r] += kt*residual;
                part[r] = leaf(acc[f + r], qt);
            }
            const float two = eight(part, lane);
            if (lane < 8) y[t*a.H*D + f + lane] = two*scale;
        }
#elif defined(PACK)
        FOR_UNROLL (short f = 0; f < RW; f += 4) {
            float4 part;
            FOR_UNROLL (short r = 0; r < 4; ++r) { acc[f + r] *= decay; part[r] = quad_sum(leaf(acc[f + r], kt)); }
            float one = finish(select(select(part.x, part.y, slot == 1), select(part.z, part.w, slot == 3), slot >= 2));
            FOR_UNROLL (short r = 0; r < 4; ++r) {
                const float residual = (value[f + r] - quad_broadcast(one, ushort(r)))*beta;
                acc[f + r] += kt*residual;
                part[r] = quad_sum(leaf(acc[f + r], qt));
            }
            one = finish(select(select(part.x, part.y, slot == 1), select(part.z, part.w, slot == 3), slot >= 2));
            if (lane < 4) y[t*a.H*D + f + lane] = one*scale;
        }
#else
        FOR_UNROLL (short r = 0; r < RW; ++r) {
            acc[r] *= decay;
            const float residual = (value[r] - simd_sum(leaf(acc[r], kt)))*beta;
            acc[r] += kt*residual;
            const float score = simd_sum(leaf(acc[r], qt));
            if (lane == 0) y[t*a.H*D + r] = score*scale;
        }
#endif
    }
    FOR_UNROLL (short r = 0; r < RW; ++r) *(device packed_float4 *)(end + state + r*D) = acc[r];
}
kernel void lanes(constant Args & a [[buffer(0)]], device const float * q [[buffer(1)]], device const float * k [[buffer(2)]], device const float * v [[buffer(3)]],
        device const float * g [[buffer(4)]], device const float * b [[buffer(5)]], device const float * s [[buffer(6)]], device float * dst [[buffer(7)]], device float * end [[buffer(8)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int TEAMS = 32/L, ROWS = TEAMS*RW;   // rows per SIMD group
    const uint team = lane/L, part = lane%L, head = tg.y, row = (tg.x*NSG + sg)*ROWS + team*RW;
    const float scale = 1.0f/sqrt((float)D);
    device const float * query = q + (head%a.KH)*D + part*N*4, * key = k + (head%a.KH)*D + part*N*4, * val = v + head*D + row;
    device float * y = dst + head*D + row;
    float4 acc[RW][N];
    FOR_UNROLL (short r = 0; r < RW; ++r) FOR_UNROLL (short i = 0; i < N; ++i) acc[r][i] = *(device const packed_float4 *)(s + (head*D + row + r)*D + (part*N + i)*4);
    float next_decay = exp(g[head]), next_beta = b[head];
    for (int t = 0; t < a.T; ++t) {
        const float decay = next_decay, beta = next_beta;
        if (t + 1 < a.T) { const uint p = head + (t + 1)*a.H; next_decay = exp(g[p]); next_beta = b[p]; }
        float4 kt[N], qt[N];
        FOR_UNROLL (short i = 0; i < N; ++i) { kt[i] = *(device const packed_float4 *)(key + t*a.nk + i*4); qt[i] = *(device const packed_float4 *)(query + t*a.nk + i*4); }
        float residual[RW];
#ifdef NOVAL
        FOR_UNROLL (short r = 0; r < RW; ++r) residual[r] = 0.5f;
#else
        FOR_UNROLL (short r = 0; r < RW; ++r) residual[r] = val[t*a.nv + r];
#endif
        FOR_UNROLL (short r = 0; r < RW; ++r) {
            float p[N];
            FOR_UNROLL (short i = 0; i < N; ++i) { acc[r][i] *= decay; p[i] = leaf(acc[r][i], kt[i]); }
            const float z = (residual[r] - total(p, lane))*beta;
            FOR_UNROLL (short i = 0; i < N; ++i) { acc[r][i] += kt[i]*z; p[i] = leaf(acc[r][i], qt[i]); }
            const float score = total(p, lane);
            if (part == 0) y[t*a.H*D + r] = score*scale;
        }
    }
    FOR_UNROLL (short r = 0; r < RW; ++r) FOR_UNROLL (short i = 0; i < N; ++i) *(device packed_float4 *)(end + (head*D + row + r)*D + (part*N + i)*4) = acc[r][i];
}
)MSL";
struct Args { int T, H, KH, nk, nv; };
int main(int argc, char ** argv) { @autoreleasepool {
    const int T = atoi(argv[1]), D = 128, H = 32, KH = 16, LAYERS = 3;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> queue = [dev newCommandQueue];
    std::map<std::string, NSDictionary *> all = {{"ref", @{}}};
    for (int l : {4, 8, 16, 32}) for (int rw : {1, 2, 4, 8}) for (int n : {1, 2, 4, 8}) {
        const int rows = 32/l*rw*n; if (128 % rows || rw*(32/l)*4 > 64) continue;
        all["L" + std::to_string(l) + "R" + std::to_string(rw) + "S" + std::to_string(n)] = @{@"L": @(l), @"RW": @(rw), @"NSG": @(n)}; }
    for (int pack : {0, 1}) for (int rw : {2, 4, 8}) for (int n : {1, 2, 4, 8}) if (128 % (rw*n) == 0 && (!pack || rw >= 4)) {
        NSMutableDictionary * d = [@{@"L": @32, @"RW": @(rw), @"NSG": @(n), @"AHEAD": @1} mutableCopy]; if (pack) d[@"PACK"] = @1;
        all[std::string(pack ? "pack" : "next") + "R" + std::to_string(rw) + "S" + std::to_string(n)] = d; }
    for (int rw : {8, 16}) for (int n : {1, 2, 4}) for (int p : {1, 2}) all["fold" + std::to_string(p) + "R" + std::to_string(rw) + "S" + std::to_string(n)] =
        [@{@"L": @32, @"RW": @(rw), @"NSG": @(n), @"AHEAD": @1, @"PACK": @(p)} mutableCopy];
    std::vector<std::string> names = {"ref"};
    for (int i = 2; i < argc; ++i) { if (!strcmp(argv[i], "all")) { for (auto & x : all) if (x.first != "ref") names.push_back(x.first); } else if (all.count(argv[i])) names.push_back(argv[i]); else printf("no variant %s\n", argv[i]); }
    std::vector<id<MTLComputePipelineState>> ps;
    for (auto & n : names) {
        auto * o = [MTLCompileOptions new]; o.preprocessorMacros = all[n]; NSError * e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(SOURCE) options:o error:&e];
        id<MTLComputePipelineState> p = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n == "ref" ? @"ref" : all[n][@"AHEAD"] ? @"ahead" : @"lanes"] error:&e] : nil;
        if (!p) fprintf(stderr, "%s %s\n", n.c_str(), e.localizedDescription.UTF8String);
        ps.push_back(p);
    }
    auto buffer = [&](size_t n) { return [dev newBufferWithLength:n*4 options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(7); std::normal_distribution<float> normal;
    NSMutableArray<id<MTLBuffer>> * sets[8]; const size_t sizes[8] = {size_t(T)*KH*D, size_t(T)*KH*D, size_t(T)*H*D, size_t(T)*H, size_t(T)*H, size_t(H)*D*D, size_t(T)*H*D, size_t(H)*D*D};
    for (int i = 0; i < 8; ++i) { sets[i] = [NSMutableArray new]; for (int l = 0; l < LAYERS; ++l) [sets[i] addObject:buffer(sizes[i])]; }
    for (int l = 0; l < LAYERS; ++l) {
        std::vector<float> base(KH*D); for (auto & x : base) x = normal(rng);
        for (int i = 0; i < 2; ++i) { float * x = (float *)sets[i][l].contents; for (int t = 0; t < T; ++t) for (int h = 0; h < KH; ++h) { float * p = x + (size_t(t)*KH + h)*D; double n = 0; for (int j = 0; j < D; ++j) { p[j] = 0.6f*base[h*D + j] + normal(rng); n += p[j]*p[j]; } for (int j = 0; j < D; ++j) p[j] /= std::sqrt(n); } }
        for (size_t i = 0; i < sizes[2]; ++i) ((float *)sets[2][l].contents)[i] = normal(rng);
        for (size_t i = 0; i < sizes[3]; ++i) { ((float *)sets[3][l].contents)[i] = -std::exp(-4 + 1.5f*normal(rng)); ((float *)sets[4][l].contents)[i] = 1/(1 + std::exp(-1.5f*normal(rng))); }
        for (size_t i = 0; i < sizes[5]; ++i) ((float *)sets[5][l].contents)[i] = 0.1f*normal(rng);
    }
    std::vector<std::vector<double>> times(names.size()); std::vector<size_t> bad(names.size()); std::vector<float> ro[LAYERS], re[LAYERS];
    Args a{T, H, KH, KH*D, H*D};
    for (int round = -1; round < 7; ++round) for (size_t j = 0; j < names.size(); ++j) {
        const size_t n = round < 0 ? j : (j + round)%names.size(); if (!ps[n]) continue;
        const int sg = n ? [all[names[n]][@"NSG"] intValue] : 4, rows = n ? 32/[all[names[n]][@"L"] intValue]*[all[names[n]][@"RW"] intValue]*sg : 16;
        if (sg*32 > (int)ps[n].maxTotalThreadsPerThreadgroup) { printf("%s skipped, %d threads\n", names[n].c_str(), (int)ps[n].maxTotalThreadsPerThreadgroup); ps[n] = nil; continue; }
        auto cb = [queue commandBuffer]; auto c = [cb computeCommandEncoder]; [c setComputePipelineState:ps[n]]; [c setBytes:&a length:sizeof a atIndex:0];
        for (int l = 0; l < LAYERS; ++l) {
            if (round < 0) for (int i : {6, 7}) memset(sets[i][l].contents, 0, sets[i][l].length);
            for (int i = 0; i < 8; ++i) [c setBuffer:sets[i][l] offset:0 atIndex:i + 1];
            [c dispatchThreadgroups:MTLSizeMake(D/rows, H, 1) threadsPerThreadgroup:n ? MTLSizeMake(32*sg, 1, 1) : MTLSizeMake(32, 4, 1)];
        }
        [c endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { printf("%s failed %s\n", names[n].c_str(), cb.error.localizedDescription.UTF8String); ps[n] = nil; continue; }
        if (round >= 0) { times[n].push_back(1000*(cb.GPUEndTime - cb.GPUStartTime)/LAYERS); continue; }
        for (int l = 0; l < LAYERS; ++l) {
            const float * y = (float *)sets[6][l].contents, * z = (float *)sets[7][l].contents;
            if (!n) { ro[l].assign(y, y + sizes[6]); re[l].assign(z, z + sizes[7]); }
            for (size_t i = 0; i < sizes[6]; ++i) bad[n] += memcmp(y + i, &ro[l][i], 4) != 0 || !std::isfinite(y[i]);
            for (size_t i = 0; i < sizes[7]; ++i) bad[n] += memcmp(z + i, &re[l][i], 4) != 0;
        }
    }
    printf("%d tokens, ms per layer\n", T);
    for (size_t n = 0; n < names.size(); ++n) { auto & t = times[n]; if (t.empty()) continue; std::sort(t.begin(), t.end()); printf("%-10s %.3f ms (min %.3f)  different %zu\n", names[n].c_str(), t[t.size()/2], t[0], bad[n]); }
} }
