// Sparse index scores of the prompt (LIGHTNING_INDEXER, four heads, 128 wide), model-free. Variants must repeat the reference bit for bit.
// The reference multiplies 8 x 8 tiles of eight heads. With four heads, half of every tile is zeros. Here one tile holds two tokens.
// t_exact_index KEYS QUERIES name...|all     name = T<tokens per threadgroup>K<key tiles per SIMD group>S<SIMD groups>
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
struct Args { int keys, tokens; };
constant int D = 128;
kernel void ref(constant Args & a [[buffer(0)]], device const float * q [[buffer(1)]], device const float * k [[buffer(2)]], device const float * w [[buffer(3)]],
        device const half * m [[buffer(4)]], device float * dst [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int key0 = tg.x*64, mine = key0 + sg*8;
    threadgroup half sk[64*128];
    for (short i = t; i < 64*8; i += 256) {
        const short ik = i/8, i16 = i%8;
        ((threadgroup half4x4 *)sk)[i] = key0 + ik < a.keys ? half4x4(((device const float4x4 *)(k + (key0 + ik)*D))[i16]) : half4x4(half4(0), half4(0), half4(0), half4(0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 mk[16];
    FOR_UNROLL (short i = 0; i < 16; ++i) simdgroup_load(mk[i], sk + sg*8*D + 8*i, D, 0, true);
    threadgroup half4 sq4[8*32]; threadgroup half * sq = (threadgroup half *)sq4;
    threadgroup float sw[8]; threadgroup float sqk[8*64];
    const int first = tg.y*8, n = min(8, a.tokens - first);
    for (short b = 0; b < n; ++b) {
        const int token = first + b;
        float score = 0;
        for (short i = t; i < 8*32; i += 256) {
            const short h = i/32;
            sq4[i] = h < 4 ? half4(((device const float4 *)(q + (token*4 + h)*D))[i%32]) : half4(0);
        }
        if (t < 8) sw[t] = t < 4 ? w[token*4 + t] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short i = 0; i < 16; ++i) { simdgroup_half8x8 mq; simdgroup_load(mq, sq + 8*i, D, 0, false); simdgroup_multiply_accumulate(acc, mq, mk[i], acc); }
        threadgroup float * p = sqk + sg*64;
        simdgroup_store(acc, p, 8, 0, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8) FOR_UNROLL (short h = 0; h < 8; ++h) score += max(p[h*8 + lane], 0.0f)*sw[h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8 && mine + lane < a.keys) dst[ulong(token)*a.keys + mine + lane] = score + float(m[ulong(token)*a.keys + mine + lane]);
    }
}
#ifdef T
// Fast math may choose another order of these additions.
inline float masked(float4 p, float4 w, float mask) {
#pragma METAL fp math_mode(safe)
    // The order the reference compiles to (search on the CPU, run 141845): heads one after another, each fused, the mask last.
    return fma(p.w, w.w, fma(p.z, w.z, fma(p.y, w.y, p.x*w.x))) + mask;
}
kernel void pairs(constant Args & a [[buffer(0)]], device const float * q [[buffer(1)]], device const float * k [[buffer(2)]], device const float * w [[buffer(3)]],
        device const half * m [[buffer(4)]], device float * dst [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short KEYS = NSG*TILES*8, THREADS = 32*NSG;
    const int key0 = tg.x*KEYS, mine = key0 + sg*TILES*8, first = tg.y*T;
    threadgroup half4 sk[KEYS*32], sq[T*4*32];
    for (short i = t; i < KEYS*32; i += THREADS) sk[i] = key0 + i/32 < a.keys ? half4(((device const float4 *)(k + (key0 + i/32)*D))[i%32]) : half4(0);
    for (short i = t; i < T*4*32; i += THREADS) sq[i] = first + i/128 < a.tokens ? half4(((device const float4 *)(q + (first*4 + i/32)*D))[i%32]) : half4(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 mk[TILES][16];
    FOR_UNROLL (short c = 0; c < TILES; ++c) FOR_UNROLL (short i = 0; i < 16; ++i) simdgroup_load(mk[c][i], (threadgroup const half *)sk + (sg*TILES + c)*8*D + 8*i, D, 0, true);
    threadgroup float room[NSG*TILES*64]; threadgroup float * p = room + sg*TILES*64;
    for (short b = 0; b < T && first + b < a.tokens; b += 2) {
        simdgroup_float8x8 acc[TILES];
        FOR_UNROLL (short c = 0; c < TILES; ++c) acc[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short i = 0; i < 16; ++i) {
            simdgroup_half8x8 mq; simdgroup_load(mq, (threadgroup const half *)sq + b*4*D + 8*i, D, 0, false);
            FOR_UNROLL (short c = 0; c < TILES; ++c) simdgroup_multiply_accumulate(acc[c], mq, mk[c][i], acc[c]);
        }
        FOR_UNROLL (short c = 0; c < TILES; ++c) simdgroup_store(acc[c], p + c*64, 8, 0, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (short i = lane; i < TILES*16; i += 32) {   // token of the pair, key tile, key
            const short key = i & 7, two = (i >> 3) & 1, c = i >> 4;
            const int token = first + b + two, at = mine + c*8 + key;
            if (token >= a.tokens || at >= a.keys) continue;
            const float4 weight = ((device const float4 *)w)[token];
#ifdef DUMP
            // The four head scores instead of the result, for the search on the CPU.
            if (at/4 < a.keys/4) dst[ulong(token)*a.keys + at] = p[c*64 + (two*4 + DUMP - 1)*8 + key];
            continue;
#endif
            float4 part;
            FOR_UNROLL (short h = 0; h < 4; ++h) part[h] = max(p[c*64 + (two*4 + h)*8 + key], 0.0f);
            dst[ulong(token)*a.keys + at] = masked(part, weight, float(m[ulong(token)*a.keys + at]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif
)MSL";
struct Args { int keys, tokens; };
int main(int argc, char ** argv) { @autoreleasepool {
    const int K = atoi(argv[1]), N = atoi(argv[2]), D = 128, LAYERS = 3;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> queue = [dev newCommandQueue];
    std::map<std::string, NSDictionary *> all = {{"ref", @{}}};
    for (int t : {2, 4, 8, 16, 32}) for (int c : {1, 2, 4}) for (int s : {1, 2, 4, 8}) if (t*4*256 + s*c*8*256 + s*c*256 <= 32768)
        all["T" + std::to_string(t) + "K" + std::to_string(c) + "S" + std::to_string(s)] = @{@"T": @(t), @"TILES": @(c), @"NSG": @(s)};
    std::vector<std::string> names = {"ref"}; bool search = false;
    for (int i = 3; i < argc; ++i) { if (!strcmp(argv[i], "search")) search = true; else if (!strcmp(argv[i], "all")) { for (auto & x : all) if (x.first != "ref") names.push_back(x.first); } else if (all.count(argv[i])) names.push_back(argv[i]); else printf("no variant %s\n", argv[i]); }
    std::vector<id<MTLComputePipelineState>> ps;
    for (auto & n : names) {
        auto * o = [MTLCompileOptions new]; o.preprocessorMacros = all[n]; NSError * e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(SOURCE) options:o error:&e];
        id<MTLComputePipelineState> p = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n == "ref" ? @"ref" : @"pairs"] error:&e] : nil;
        if (!p) fprintf(stderr, "%s %s\n", n.c_str(), e.localizedDescription.UTF8String);
        ps.push_back(p);
    }
    std::mt19937 rng(7); std::normal_distribution<float> normal;
    const size_t sizes[5] = {size_t(N)*4*D*4, size_t(K)*D*4, size_t(N)*16, size_t(N)*K*2, size_t(N)*K*4};
    NSMutableArray<id<MTLBuffer>> * sets[5];
    for (int i = 0; i < 5; ++i) { sets[i] = [NSMutableArray new]; for (int l = 0; l < LAYERS; ++l) [sets[i] addObject:[dev newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared]]; }
    for (int l = 0; l < LAYERS; ++l) {
        for (int i = 0; i < 2; ++i) { float * x = (float *)sets[i][l].contents; for (size_t j = 0; j < sizes[i]/4; ++j) x[j] = 0.1f*normal(rng) + 0.02f*float(j % 5); }
        for (size_t j = 0; j < sizes[2]/4; ++j) ((float *)sets[2][l].contents)[j] = 0.3f*normal(rng);
        __fp16 * m = (__fp16 *)sets[3][l].contents;
        for (int t = 0; t < N; ++t) for (int j = 0; j < K; ++j) m[size_t(t)*K + j] = j <= K - N/4 + t/4 ? (j % 97 == 3 ? -0.5f : 0.0f) : -INFINITY;
    }
    Args a{K, N}; std::vector<std::vector<double>> times(names.size()); std::vector<size_t> bad(names.size()); std::vector<float> right[LAYERS];
    for (int round = -1; round < 7; ++round) for (size_t j = 0; j < names.size(); ++j) {
        const size_t n = round < 0 ? j : (j + round)%names.size(); if (!ps[n]) continue;
        const int sg = n ? [all[names[n]][@"NSG"] intValue] : 8, keys = n ? sg*8*[all[names[n]][@"TILES"] intValue] : 64, tokens = n ? [all[names[n]][@"T"] intValue] : 8;
        if (sg*32 > (int)ps[n].maxTotalThreadsPerThreadgroup) { printf("%s skipped, %d threads\n", names[n].c_str(), (int)ps[n].maxTotalThreadsPerThreadgroup); ps[n] = nil; continue; }
        auto cb = [queue commandBuffer]; auto c = [cb computeCommandEncoder]; [c setComputePipelineState:ps[n]]; [c setBytes:&a length:sizeof a atIndex:0];
        for (int l = 0; l < LAYERS; ++l) {
            if (round < 0) memset(sets[4][l].contents, 0x7f, sizes[4]);
            for (int i = 0; i < 5; ++i) [c setBuffer:sets[i][l] offset:0 atIndex:i + 1];
            [c dispatchThreadgroups:MTLSizeMake((K + keys - 1)/keys, (N + tokens - 1)/tokens, 1) threadsPerThreadgroup:MTLSizeMake(32*sg, 1, 1)];
        }
        [c endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { printf("%s failed %s\n", names[n].c_str(), cb.error.localizedDescription.UTF8String); ps[n] = nil; continue; }
        if (round >= 0) { times[n].push_back(1000*(cb.GPUEndTime - cb.GPUStartTime)/LAYERS); continue; }
        for (int l = 0; l < LAYERS; ++l) {
            const float * y = (float *)sets[4][l].contents; const size_t count = sizes[4]/4;
            if (!n) right[l].assign(y, y + count);
            for (size_t i = 0; i < count; ++i) bad[n] += memcmp(y + i, &right[l][i], 4) != 0 || std::isnan(y[i]) || y[i] > 1e30f;
        }
    }
    if (search) {   // Which order of additions does the reference use? Terms 0-3 are the heads, 4 is the mask.
        std::vector<float> head[4];
        for (int h = 0; h < 4; ++h) {
            auto * o = [MTLCompileOptions new]; o.preprocessorMacros = @{@"T": @8, @"TILES": @1, @"NSG": @8, @"DUMP": @(h + 1)}; NSError * e = nil;
            auto p = [dev newComputePipelineStateWithFunction:[[dev newLibraryWithSource:@(SOURCE) options:o error:&e] newFunctionWithName:@"pairs"] error:&e];
            auto cb = [queue commandBuffer]; auto c = [cb computeCommandEncoder]; [c setComputePipelineState:p]; [c setBytes:&a length:sizeof a atIndex:0];
            for (int i = 0; i < 5; ++i) [c setBuffer:sets[i][0] offset:0 atIndex:i + 1];
            [c dispatchThreadgroups:MTLSizeMake((K + 63)/64, (N + 7)/8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [c endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float * y = (float *)sets[4][0].contents; head[h].assign(y, y + sizes[4]/4);
        }
        const float * w = (float *)sets[2][0].contents; const __fp16 * m = (__fp16 *)sets[3][0].contents;
        int order[5] = {0, 1, 2, 3, 4};
        struct Found { size_t zero, half; std::string name; }; std::vector<Found> found;
        do for (int fused = 0; fused < 2; ++fused) for (int tree = 0; tree < 3; ++tree) {
            size_t miss[2] = {};
            for (size_t i = 0; i < 40000; ++i) {
                const size_t t = i*7 % N, j = (i*31) % (K - N/4), at = t*K + j;
                if (std::isinf(float(m[at]))) continue;
                auto term = [&](int z) { return z == 4 ? float(m[at]) : float(std::max(head[z][at], 0.f)*w[t*4 + z]); };
                auto add = [&](float s, int z) { return z == 4 ? s + float(m[at]) : fused ? std::fma(std::max(head[z][at], 0.f), w[t*4 + z], s) : s + term(z); };
                float s;
                if (tree == 0) { s = term(order[0]); for (int z = 1; z < 5; ++z) s = add(s, order[z]); }
                else if (tree == 1) { volatile float x = add(term(order[0]), order[1]), y = add(term(order[2]), order[3]); s = add(x + y, order[4]); }
                else { volatile float x = add(term(order[0]), order[1]), y = add(add(term(order[2]), order[3]), order[4]); s = x + y; }
                miss[m[at] != 0] += memcmp(&s, &right[0][at], 4) != 0;
            }
            std::string name = std::string(fused ? "fma " : "mul ") + (tree == 0 ? "chain " : tree == 1 ? "(ab+cd)+e " : "ab+cde ");
            for (int z : order) name += char('0' + z);
            found.push_back({miss[0], miss[1], name});
        } while (std::next_permutation(order, order + 5));
        std::sort(found.begin(), found.end(), [](const Found & x, const Found & y) { return x.zero + 50*x.half < y.zero + 50*y.half; });
        for (int i = 0; i < 12; ++i) printf("%-24s wrong with mask 0: %zu, with mask -0.5: %zu\n", found[i].name.c_str(), found[i].zero, found[i].half);
    }
    printf("%d keys, %d tokens, ms per layer\n", K, N);
    for (size_t n = 0; n < names.size(); ++n) { auto & t = times[n]; if (t.empty()) continue; std::sort(t.begin(), t.end()); printf("%-10s %.3f ms (min %.3f)  different %zu\n", names[n].c_str(), t[t.size()/2], t[0], bad[n]); }
} }
