// Expert layers of a short verification: today's paired kernels against one unpack per distinct expert.
// usage: probe stack.metal [rounds]     Synthetic weights, all outputs compared with FP64.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>
struct Args { int32_t nei0, nei1; uint64_t nbi1; int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02; int32_t ne10, ne11, ne12, ne13;
    uint64_t nb10, nb11, nb12; int32_t ne0, ne1; uint64_t nb1; int32_t nr0; };
static float h2f(const uint8_t * p) { __fp16 v; memcpy(&v, p, 2); return v; }
static const double TABLE[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static double iq4(const uint8_t * row, int k) {
    const uint8_t * b = row + k/256*136; const int g = k%256/32, j = k%32; uint16_t h; memcpy(&h, b + 2, 2);
    const int ls = (((b[4 + g/2] >> (4*(g%2))) & 15) | (((h >> (2*g)) & 3) << 4)) - 32, v = b[8 + 16*g + j%16];
    return double(h2f(b))*ls*TABLE[j < 16 ? v & 15 : v >> 4];
}
static double q4(const uint8_t * row, int k) {
    const uint8_t * b = row + k/256*144, * s = b + 4; const int g = k%256/32, j = k%32;
    const int sc = g < 4 ? s[g] & 63 : (s[4 + g] & 15) | ((s[g - 4] >> 6) << 4), mn = g < 4 ? s[4 + g] & 63 : (s[4 + g] >> 4) | ((s[g] >> 6) << 4);
    return double(h2f(b))*sc*((b[16 + 32*(g/2) + j] >> (4*(g & 1))) & 15) - double(h2f(b + 2))*mn;
}
int main(int argc, char ** argv) { @autoreleasepool {
    const int rounds = argc > 2 ? atoi(argv[2]) : 9, E = 256, COPIES = 10;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    NSError * error = nil;
    MTLCompileOptions * o = [MTLCompileOptions new];
    o.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    o.preprocessorMacros = @{@"GGML_METAL_HAS_BF16": @"1", @"GGML_METAL_HAS_TENSOR": @"1"};
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error] options:o error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    std::map<std::string, id<MTLComputePipelineState>> made;
    auto pipe = [&](const std::string & n) {
        if (made.count(n)) return made[n];
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n.c_str())] error:&error];
        if (!p) { fprintf(stderr, "%s: %s\n", n.c_str(), error.localizedDescription.UTF8String); exit(1); }
        return made[n] = p; };
    auto buffer = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(5); std::normal_distribution<float> normal;
    const size_t r4 = 8*136, e4 = 512*r4, rd = 2*144, ed = 2048*rd;
    id<MTLBuffer> gate = buffer(e4*E), up = buffer(e4*E), down = buffer(ed*E);
    for (id<MTLBuffer> w : {gate, up, down}) {
        uint8_t * b = (uint8_t *)w.contents; const size_t n = w.length, block = w == down ? 144 : 136;
        for (size_t i = 0; i + 4 <= n; i += 4) { uint32_t v = rng(); memcpy(b + i, &v, 4); }
        for (size_t i = 0; i < n; i += block) { const __fp16 d = 1e-5*(1 + (rng()%100)/50.), m = 2e-4; memcpy(b + i, &d, 2); if (block == 144) memcpy(b + i + 2, &m, 2); }
    }
    for (int T : {4, 8, 2, 6}) {
        const int S = 8*T;
        id<MTLBuffer> x = buffer(2048*T*4), ids = buffer(S*4*COPIES), plan = buffer(S*16), glu = buffer(size_t(S)*512*4*COPIES), out = buffer(size_t(S)*2048*4*COPIES);
        for (int i = 0; i < 2048*T; ++i) ((float *)x.contents)[i] = 3*normal(rng);
        double distinct = 0;
        for (int c = 0; c < COPIES; ++c) {
            // A popular pool per layer gives about 21 distinct experts for four tokens.
            std::vector<int> pool(E); for (int i = 0; i < E; ++i) pool[i] = i; std::shuffle(pool.begin(), pool.end(), rng);
            std::set<int> all; int * id_ = (int *)ids.contents + S*c;
            for (int t = 0; t < T; ++t) { std::set<int> mine; while (mine.size() < 8) mine.insert(pool[rng()%2 ? rng()%14 : rng()%E]); int k = 0; for (int e : mine) id_[8*t + k++] = e; std::shuffle(id_ + 8*t, id_ + 8*t + 8, rng); all.insert(mine.begin(), mine.end()); }
            if (c == 1) id_[3] = -1;
            distinct += double(all.size())/COPIES;
        }
        std::vector<double> rg(size_t(S)*512*COPIES), ro(size_t(S)*2048*COPIES);
        double * g_ = rg.data(), * o_ = ro.data();
        dispatch_apply(size_t(S)*COPIES, dispatch_get_global_queue(0, 0), ^(size_t s) {
            const int e = ((const int *)ids.contents)[s]; if (e < 0) return;
            const float * y = (const float *)x.contents + (s%S)/8*2048;
            for (int r = 0; r < 512; ++r) { double g = 0, u = 0;
                for (int k = 0; k < 2048; ++k) { g += iq4((const uint8_t *)gate.contents + e4*e + r4*r, k)*y[k]; u += iq4((const uint8_t *)up.contents + e4*e + r4*r, k)*y[k]; }
                g_[s*512 + r] = g/(1 + std::exp(-g))*u; }
            for (int r = 0; r < 2048; ++r) { double v = 0; for (int k = 0; k < 512; ++k) v += q4((const uint8_t *)down.contents + ed*e + rd*r, k)*g_[s*512 + k]; o_[s*2048 + r] = v; }
        });
        struct Arm { std::string glu, down; int gr, gs, dr, ds; bool tile; };
        std::vector<Arm> arms = {{T == 4 ? "kernel_mp_joint_glu" : "kernel_mp_joint_glu_wide", "kernel_mp_joint_down", 4, 2, 16, 2, false}};
        for (int a : {2, 4, 8}) arms.push_back({"kernel_mp_tile_glu_" + std::to_string(a), "kernel_mp_tile_down_2", 32, a, 32, 2, true});
        for (int a : {1, 4}) arms.push_back({"kernel_mp_tile_glu_4", "kernel_mp_tile_down_" + std::to_string(a), 32, 4, 32, a, true});
        std::vector<std::vector<double>> times(arms.size()); std::vector<std::string> notes(arms.size());
        for (int round = -2; round < rounds; ++round) for (size_t i0 = 0; i0 < arms.size(); ++i0) {
            const size_t i = (i0 + round + 2)%arms.size(); const Arm & m = arms[i];
            id<MTLComputePipelineState> pg = pipe(m.glu), pd = pipe(m.down);
            if (round == -2) { memset(glu.contents, 0xff, glu.length); memset(out.contents, 0xff, out.length); }
            id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int c = 0; c < COPIES; ++c) {
                Args a = {}; a.nei0 = 8; a.nei1 = T; a.nbi1 = 32; a.ne00 = 2048; a.ne01 = 512; a.ne02 = E; a.nb00 = 136; a.nb01 = r4; a.nb02 = e4;
                a.ne10 = 2048; a.ne11 = 1; a.ne12 = T; a.ne13 = 1; a.nb10 = 4; a.nb11 = a.nb12 = 8192; a.ne0 = 512; a.ne1 = 8; a.nb1 = 2048; a.nr0 = 2;
                [e setComputePipelineState:pg]; [e setBytes:&a length:sizeof a atIndex:0];
                [e setBuffer:plan offset:0 atIndex:1]; [e setBuffer:gate offset:0 atIndex:2]; [e setBuffer:x offset:0 atIndex:3];
                [e setBuffer:glu offset:size_t(S)*2048*c atIndex:4]; [e setBuffer:ids offset:S*4*c atIndex:5]; [e setBuffer:up offset:0 atIndex:6];
                [e setThreadgroupMemoryLength:m.tile ? m.gs*2*T*128 : 128 atIndex:0]; [e setThreadgroupMemoryLength:64 atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(512/m.gr, 1, S) threadsPerThreadgroup:MTLSizeMake(32*m.gs, 1, 1)];
                a.ne0 = 2048; a.nb01 = rd; a.nb02 = ed;
                [e setComputePipelineState:pd]; [e setBytes:&a length:sizeof a atIndex:0];
                [e setBuffer:down offset:0 atIndex:2]; [e setBuffer:glu offset:size_t(S)*2048*c atIndex:3]; [e setBuffer:out offset:size_t(S)*8192*c atIndex:4];
                [e setThreadgroupMemoryLength:m.tile ? m.ds*T*128 : 128 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake(2048/m.dr, 1, S) threadsPerThreadgroup:MTLSizeMake(32*m.ds, 1, 1)];
            }
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
            if (round >= 0) times[i].push_back(1e6*(cb.GPUEndTime - cb.GPUStartTime)/COPIES);
            else if (round == -2) {
                double err = 0, ref = 0, worst = 0; size_t bad = 0; const float * v = (const float *)out.contents;
                for (size_t s = 0; s < size_t(S)*COPIES; ++s) { double norm = 0; for (int r = 0; r < 2048; ++r) norm += ro[s*2048 + r]*ro[s*2048 + r]; norm = std::sqrt(norm/2048);
                    for (int r = 0; r < 2048; ++r) { const double d = std::fabs(v[s*2048 + r] - ro[s*2048 + r]); err += d*d; const double z = norm ? d/norm : d; if (!(z < 2e-2)) ++bad; worst = std::max(worst, z); } ref += norm*norm*2048; }
                notes[i] = [NSString stringWithFormat:@"rms %.1e worst %.1e bad %zu", std::sqrt(err/ref), worst, bad].UTF8String;
            }
        }
        for (size_t i = 0; i < arms.size(); ++i) { auto & t = times[i]; std::sort(t.begin(), t.end());
            printf("w%d distinct %.1f %s + %s  %.2f us max %.2f  %.0f GB/s %s\n", T, distinct, arms[i].glu.c_str() + 7, arms[i].down.c_str() + 7, t[t.size()/2], t.back(), distinct*(2*e4 + ed)/t[t.size()/2]/1e3, notes[i].c_str()); }
        fflush(stdout);
    }
    // Q6_K gates of four streams (256 inputs) and the mix they control.
    const uint32_t W = 2048; const int COP = 40; const size_t gb = size_t(4)*W*210;
    id<MTLBuffer> gw = buffer(gb*COP);
    for (size_t i = 0; i + 4 <= gw.length; i += 4) { uint32_t v = rng(); memcpy((char *)gw.contents + i, &v, 4); }
    for (size_t i = 0; i < gw.length; i += 210) { const __fp16 d = 2e-4*(1 + (rng()%100)/100.); memcpy((char *)gw.contents + i + 208, &d, 2);
        for (int k = 0; k < 16; ++k) ((int8_t *)gw.contents)[i + 192 + k] = int(rng()%128) - 64; }
    auto q6 = [](const uint8_t * b, int k) { const int half = k/128, m = k%128, j = m%32, g = m/32;
        const int lo = (b[64*half + (g%2)*32 + j] >> (g/2*4)) & 15, hi = (b[128 + 32*half + j] >> (2*g)) & 3;
        return double(h2f(b + 208))*((const int8_t *)b)[192 + 8*half + m/16]*((lo | (hi << 4)) - 32); };
    for (uint32_t T : {4u, 8u, 2u, 3u, 5u, 6u, 7u}) {
        id<MTLBuffer> x = buffer(256*T*4), hidden = buffer(size_t(4)*W*T*4), out = buffer(size_t(W)*T*4*COP);
        for (int i = 0; i < int(256*T); ++i) ((float *)x.contents)[i] = normal(rng);
        for (size_t i = 0; i < size_t(4)*W*T; ++i) ((float *)hidden.contents)[i] = normal(rng);
        std::vector<double> ref(size_t(W)*T*COP); double * o_ = ref.data(); const float scale = 0.5f;
        dispatch_apply(size_t(W)*COP, dispatch_get_global_queue(0, 0), ^(size_t z) {
            const size_t c = z/W, r = z%W;
            for (uint32_t t = 0; t < T; ++t) { double sum = 0;
                for (int h = 0; h < 4; ++h) { double g = 0; const uint8_t * b = (const uint8_t *)gw.contents + gb*c + (h*W + r)*210;
                    for (int k = 0; k < 256; ++k) g += q6(b, k)*((const float *)x.contents)[256*t + k];
                    sum += double(((const float *)hidden.contents)[(4*t + h)*W + r])/(1 + std::exp(-g)); }
                o_[(c*T + t)*W + r] = scale*sum; } });
        for (int arm = T == 4 ? 0 : 1; arm < 2; ++arm) {
            id<MTLComputePipelineState> p = pipe(arm ? "kernel_mp_tile_gate" : "kernel_mp_verify_gate"); std::vector<double> times;
            memset(out.contents, 0xff, out.length); std::string note;
            for (int round = -2; round < rounds; ++round) {
                id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setComputePipelineState:p];
                for (int c = 0; c < COP; ++c) {
                    const int b = arm ? 3 : 1;
                    [e setBytes:&W length:4 atIndex:0]; if (arm) [e setBytes:&T length:4 atIndex:1]; [e setBytes:&scale length:4 atIndex:arm ? 2 : 5];
                    [e setBuffer:gw offset:gb*c atIndex:b]; [e setBuffer:x offset:0 atIndex:b + 1]; [e setBuffer:hidden offset:0 atIndex:b + 2]; [e setBuffer:out offset:size_t(W)*T*4*c atIndex:b + 3];
                    if (arm) [e setThreadgroupMemoryLength:4*T*128 atIndex:0];
                    [e dispatchThreadgroups:MTLSizeMake(arm ? W/32 : W/4, 1, 1) threadsPerThreadgroup:MTLSizeMake(arm ? 128 : 64, 1, 1)];
                }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
                if (round >= 0) times.push_back(1e6*(cb.GPUEndTime - cb.GPUStartTime)/COP);
                if (round == -2) { double err = 0, all = 0, worst = 0; size_t bad = 0; const float * v = (const float *)out.contents;
                    for (size_t i = 0; i < ref.size(); ++i) { const double d = std::fabs(v[i] - ref[i]); err += d*d; all += ref[i]*ref[i]; if (!(d < 1e-2)) ++bad; worst = std::max(worst, d); }
                    note = [NSString stringWithFormat:@"rms %.1e worst %.1e bad %zu", std::sqrt(err/all), worst, bad].UTF8String; }
            }
            std::sort(times.begin(), times.end());
            printf("gate w%u %s %.2f us max %.2f %s\n", T, arm ? "tile" : "today", times[times.size()/2], times.back(), note.c_str()); fflush(stdout);
        }
    }
} }
