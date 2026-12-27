// Model-free probe of the routed-expert block with real routes and random quantized weights.
// probe SHADER ROUTES LAYERS REPEATS  then lines "name map glu cols down cols memglu memdown width" on stdin
// Prints GPU ms per layer for the route map plus input copy, gate/up, down and all together, and
// compares every down output with the first line's.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
struct Args { int ne00, ne02; unsigned long nb01, nb02, nb03; int ne11; unsigned long nb10, nb11, nb12, nb13; int ne20, ne0, ne1; short r2, r3; int tile_width; };
struct MapArgs { int ne10, ne11; unsigned long nb11, nb12; int ne21, ne20; unsigned long nb21; int tile_width; };
struct Config { std::string name, map, glu, down; int gc, dc, gm, dm, width, gt, dt; std::string reduce = "kernel_moe_reduce_f32"; int slabs = 1; };
#ifndef TOKENS
#define TOKENS 2048
#endif
constexpr int K = 2048, F = 512, N = TOKENS, S = 8, E = 256;
static uint64_t seed = 88172645463325252ull;
static uint64_t next() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }
int main(int argc, char ** argv) { @autoreleasepool {
    std::ifstream f(argv[1]);
    std::string source((std::istreambuf_iterator<char>(f)), {});
    const int L = atoi(argv[3]), repeats = atoi(argv[4]);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions * options = [MTLCompileOptions new];
    options.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    NSError * error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(source.c_str()) options:options error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    std::map<std::string, id<MTLComputePipelineState>> made;
    auto pipe = [&](const std::string & name) {
        auto & p = made[name];
        if (!p) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(name.c_str())];
            if (fn) p = [dev newComputePipelineStateWithFunction:fn error:&error];
            if (!p) fprintf(stderr, "%s: %s\n", name.c_str(), fn ? error.localizedDescription.UTF8String : "missing");
        }
        return p;
    };
    std::vector<Config> configs;
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream in(line);
        Config c;
        if (in >> c.name >> c.map >> c.glu >> c.gc >> c.down >> c.dc >> c.gm >> c.dm >> c.width >> c.gt >> c.dt >> c.reduce >> c.slabs) configs.push_back(c);
    }
    std::ifstream rf(argv[2], std::ios::binary);
    int head[4];
    rf.read((char *)head, 16);
    std::vector<int> routes(size_t(head[0])*N*S);
    rf.read((char *)routes.data(), routes.size()*4);
    auto buffer = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    struct Layer { id<MTLBuffer> gate, up, down, x, ids, wg, wd, xs, gs, g8; };
    std::vector<Layer> layers(L);
    const size_t iq = size_t(E)*F*(K/256)*136, qk = size_t(E)*K*(F/256)*144;
    auto fill = [&](id<MTLBuffer> b, size_t n, bool q4) {
        auto * p = (uint64_t *)b.contents;
        for (size_t i = 0; i < n/8; ++i) p[i] = next();
        const size_t step = q4 ? 144 : 136;
        for (size_t i = 0; i < n; i += step) {
            auto * h = (__fp16 *)((char *)b.contents + i);
            h[0] = q4 ? 1e-3f*(1 + (next()%100)*0.01f) : 1e-4f*(1 + (next()%100)*0.01f);
            if (q4) h[1] = 7e-3f*(1 + (next()%100)*0.01f);
        }
    };
    for (int l = 0; l < L; ++l) {
        auto & y = layers[l];
        y.gate = buffer(iq); y.up = buffer(iq); y.down = buffer(qk); y.x = buffer(size_t(N)*K*4); y.ids = buffer(size_t(N)*S*4);
        fill(y.gate, iq, false); fill(y.up, iq, false); fill(y.down, qk, true);
        for (size_t i = 0; i < size_t(N)*K; ++i) ((float *)y.x.contents)[i] = 0.2f*normal(rng);
        memcpy(y.ids.contents, routes.data() + size_t(l*(head[0]/L))*N*S, size_t(N)*S*4);
    }
    // Scratch is shared by the layers of one phase only when the whole block runs.
    std::vector<id<MTLBuffer>> tpe(L), order(L), half_(L), glu(L), out(L), mixed(L);
    const size_t bytes = size_t(N)*S*K*4;
    for (int l = 0; l < L; ++l) { tpe[l] = buffer(1 << 16); order[l] = buffer(1 << 17); half_[l] = buffer(size_t(N)*K*2); glu[l] = buffer(size_t(N)*S*F*2); out[l] = buffer(bytes); mixed[l] = buffer(bytes/S); }
    id<MTLBuffer> gains = buffer(size_t(N)*S*4);
    for (int i = 0; i < N*S; ++i) ((float *)gains.contents)[i] = 0.05f + (next()%1000)*2e-4f;
    auto q8 = [](const std::string & s) { return s.find("q8") != std::string::npos; };
    std::vector<std::vector<char>> ref(L), refm(L);
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (pipe("scales_iq4")) for (auto & y : layers) {
        y.wg = buffer(size_t(E)*1024*4); y.wd = buffer(size_t(E)*2048*4); y.xs = buffer(N*4); y.gs = buffer(N*S*4); y.g8 = buffer(size_t(N)*S*F);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        auto run = [&](const char * k, id<MTLBuffer> w, id<MTLBuffer> out, int at, int rows) {
            const int a[4] = {at};
            [e setComputePipelineState:pipe(k)]; [e setBuffer:w offset:0 atIndex:0]; [e setBuffer:out offset:0 atIndex:1]; [e setBytes:a length:16 atIndex:2];
            [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };
        run("scales_iq4", y.gate, y.wg, 0, E*F); run("scales_iq4", y.up, y.wg, 512, E*F); run("scales_q4", y.down, y.wd, 0, E*K);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    auto round = [&](id<MTLComputeCommandEncoder> e, const char * k, id<MTLBuffer> x, id<MTLBuffer> out, id<MTLBuffer> scales, int rows) {
        [e setComputePipelineState:pipe(k)]; [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:out offset:0 atIndex:1]; [e setBuffer:scales offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    };
    const int tiles = (N*S + 31)/32 + E - 1;
    // "busyA_32": unpack up to 32 busy experts once. The scratch is shared by all layers.
    auto cap = [](const Config & c) { return c.name.compare(0, 4, "busy") ? 0 : atoi(c.name.c_str() + 6); };
    int most = 0;
    for (auto & c : configs) most = std::max(most, cap(c));
    std::vector<id<MTLBuffer>> table(L), list(L);
    id<MTLBuffer> cg = nil, cd = nil, gathered = nil;
    if (most) {
        cg = buffer(size_t(most)*1024*K); cd = buffer(size_t(most)*2048*F); gathered = buffer(size_t(N*S + 64)*K);
        for (int l = 0; l < L; ++l) { table[l] = buffer(E*4); list[l] = buffer((E + 1)*4); layers[l].g8 = buffer(size_t(N*S + 64)*F); }
    }
    auto prepare = [&](id<MTLComputeCommandEncoder> e, const Config & c, int l) {
        const int a[4] = {cap(c), 2};
        [e setComputePipelineState:pipe("busy_plan")]; [e setBuffer:tpe[l] offset:0 atIndex:0]; [e setBuffer:table[l] offset:0 atIndex:1]; [e setBuffer:list[l] offset:0 atIndex:2]; [e setBytes:a length:16 atIndex:3];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e setComputePipelineState:pipe("busy_unpack_glu")]; [e setBuffer:layers[l].gate offset:0 atIndex:0]; [e setBuffer:layers[l].up offset:0 atIndex:1]; [e setBuffer:layers[l].wg offset:0 atIndex:2]; [e setBuffer:list[l] offset:0 atIndex:3]; [e setBuffer:cg offset:0 atIndex:4];
        [e dispatchThreads:MTLSizeMake(128, 1024, cap(c)) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e setComputePipelineState:pipe("busy_unpack_down")]; [e setBuffer:layers[l].down offset:0 atIndex:0]; [e setBuffer:layers[l].wd offset:0 atIndex:2]; [e setBuffer:cd offset:0 atIndex:4];
        [e dispatchThreads:MTLSizeMake(32, 2048, cap(c)) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        if (c.name[4] != 'B') return;
        [e setComputePipelineState:pipe("busy_gather")]; [e setBuffer:half_[l] offset:0 atIndex:0]; [e setBuffer:tpe[l] offset:0 atIndex:1]; [e setBuffer:order[l] offset:0 atIndex:2]; [e setBuffer:table[l] offset:0 atIndex:3]; [e setBuffer:gathered offset:0 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    auto map_ = [&](id<MTLComputeCommandEncoder> e, const Config & c, int l) {
        MapArgs a{K, 1, K*4ul, K*4ul, N, S, S*4ul, c.width};
        [e setComputePipelineState:pipe(c.map)]; [e setBytes:&a length:sizeof a atIndex:0];
        [e setBuffer:layers[l].ids offset:0 atIndex:1]; [e setBuffer:tpe[l] offset:0 atIndex:2]; [e setBuffer:order[l] offset:0 atIndex:3];
        [e setThreadgroupMemoryLength:8192 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(E, 1, 1)];
        if (q8(c.glu)) { round(e, c.glu.find("deci") != std::string::npos ? "round_p" : "round_x", layers[l].x, half_[l], layers[l].xs, N); if (cap(c)) prepare(e, c, l); return; }
        [e setComputePipelineState:pipe("kernel_mp_stage")]; [e setBuffer:layers[l].x offset:0 atIndex:0]; [e setBuffer:half_[l] offset:0 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(size_t(N)*K*2/256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    };
    auto product = [&](id<MTLComputeCommandEncoder> e, const Config & c, int l, bool down, int slab = 0) {
        const int part = down ? K/c.slabs : 0;
        Args a{};
        a.ne00 = down ? F : K; a.ne02 = E; a.nb01 = down ? F/256*144 : K/256*136; a.nb02 = a.nb01*(down ? K : F);
        a.ne11 = 1; a.nb10 = 4; a.nb11 = a.nb12 = K*4ul; a.ne20 = S; a.ne0 = down ? K : F; a.ne1 = S; a.tile_width = c.width;
        const int cols = down ? c.dc : c.gc;
        const bool q = q8(down ? c.down : c.glu);
        if (down && q) round(e, "round_g", glu[l], layers[l].g8, layers[l].gs, N*S);
        if (cap(c)) {
            const bool direct = c.name[4] == 'B';
            [e setComputePipelineState:pipe(std::string(direct ? "busyB" : "busyA") + (down ? "_down" : "_glu"))];
            [e setBuffer:down ? cd : cg offset:0 atIndex:1]; [e setBuffer:down ? layers[l].g8 : direct ? gathered : half_[l] offset:0 atIndex:2];
            [e setBuffer:tpe[l] offset:0 atIndex:3]; [e setBuffer:order[l] offset:0 atIndex:4]; [e setBuffer:down ? out[l] : glu[l] offset:0 atIndex:5];
            [e setBuffer:down ? layers[l].wd : layers[l].wg offset:0 atIndex:7]; [e setBuffer:down ? layers[l].gs : layers[l].xs offset:0 atIndex:8]; [e setBuffer:table[l] offset:0 atIndex:9];
            [e setThreadgroupMemoryLength:16384 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(tiles, down ? 16 : 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [e setComputePipelineState:pipe((down ? c.down : c.glu) + (cap(c) ? "_rest" : ""))];
        if (q) { [e setBuffer:down ? layers[l].wd : layers[l].wg offset:0 atIndex:7]; [e setBuffer:down ? layers[l].gs : layers[l].xs offset:0 atIndex:8]; } [e setBytes:&a length:sizeof a atIndex:0];
        [e setBuffer:down ? layers[l].down : layers[l].gate offset:slab*part*a.nb01 atIndex:1]; [e setBuffer:down ? (q ? layers[l].g8 : glu[l]) : half_[l] offset:0 atIndex:2];
        [e setBuffer:tpe[l] offset:0 atIndex:3]; [e setBuffer:order[l] offset:0 atIndex:4]; [e setBuffer:down ? out[l] : glu[l] offset:slab*part*4 atIndex:5];
        [e setBuffer:layers[l].up offset:0 atIndex:6]; [e setThreadgroupMemoryLength:down ? c.dm : c.gm atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(tiles, ((down ? part : F) + cols - 1)/cols, 1) threadsPerThreadgroup:MTLSizeMake(down ? c.dt : c.gt, 1, 1)];
    };
    auto reduce = [&](id<MTLComputeCommandEncoder> e, const Config & c, int l, int slab) {
        const int a[2] = {K, N}, part = K/c.slabs, each = c.reduce == "reduce4" ? 4 : c.reduce == "reduce16" ? 16 : 1, nth = std::min(256, part/each);
        [e setComputePipelineState:pipe(c.reduce)]; [e setBytes:a length:8 atIndex:0];
        [e setBuffer:out[l] offset:slab*part*4 atIndex:1]; [e setBuffer:gains offset:0 atIndex:2]; [e setBuffer:mixed[l] offset:slab*part*4 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(N, part/each/nth, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    };
    std::vector<std::vector<std::vector<double>>> t(configs.size(), std::vector<std::vector<double>>(6));
    std::vector<std::string> verdict(configs.size(), "?");
    // Rotate the configurations so that drift spreads over all of them.
    for (int r = -1; r < repeats; ++r) for (size_t i = 0; i < configs.size(); ++i) {
        const size_t ci = r < 0 ? i : (i + r)%configs.size();
        const Config & c = configs[ci];
        if (!pipe(c.map) || !pipe(c.glu) || !pipe(c.down) || !pipe(c.reduce)) { verdict[ci] = "failed"; continue; }
        if (c.gt > (int)pipe(c.glu).maxTotalThreadsPerThreadgroup || c.dt > (int)pipe(c.down).maxTotalThreadsPerThreadgroup) {
            char b[80]; snprintf(b, sizeof b, "threads %d %d", (int)pipe(c.glu).maxTotalThreadsPerThreadgroup, (int)pipe(c.down).maxTotalThreadsPerThreadgroup); verdict[ci] = b; continue; }
        if (r < 0) for (int l = 0; l < L; ++l) memset(out[l].contents, 0, bytes);
        for (int part = 0; part < 6; ++part) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int l = 0; l < L; ++l) {
                if (part == 0 || part == 3) map_(e, c, l);
                if (part == 1 || part == 3) product(e, c, l, false);
                if (part == 2 || part == 3) for (int s = 0; s < c.slabs; ++s) product(e, c, l, true, s);
                if (part == 4) for (int s = 0; s < c.slabs; ++s) reduce(e, c, l, s);
                if (part == 5) { map_(e, c, l); product(e, c, l, false); for (int s = 0; s < c.slabs; ++s) { product(e, c, l, true, s); reduce(e, c, l, s); } }
            }
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) { fprintf(stderr, "%s: %s\n", c.name.c_str(), cb.error.localizedDescription.UTF8String); verdict[ci] = "error"; break; }
            if (r >= 0) t[ci][part].push_back((cb.GPUEndTime - cb.GPUStartTime)*1000/L);
        }
        if (r < 0) {
            size_t wrong = 0; int sums = 0; double worst = 0, rms = 0, off = 0; uint64_t hash = 1469598103934665603ull;
            for (int l = 0; l < L; ++l) {
                auto * p = (const float *)out[l].contents;
                if (ci == 0) { ref[l].assign((char *)p, (char *)p + bytes); refm[l].assign((char *)mixed[l].contents, (char *)mixed[l].contents + bytes/S); }
                sums += memcmp(refm[l].data(), mixed[l].contents, bytes/S) != 0;
                auto * q = (const float *)ref[l].data();
                for (size_t j = 0; j < bytes/4; ++j) { wrong += memcmp(p + j, q + j, 4) != 0; worst = std::max(worst, double(fabsf(p[j] - q[j]))); rms += double(q[j])*q[j]; off += double(p[j] - q[j])*(p[j] - q[j]); uint32_t u; memcpy(&u, p + j, 4); hash = (hash ^ u)*1099511628211ull; }
            }
            char b[240]; snprintf(b, sizeof b, "%s wrong %zu, %d wrong sums, worst %.3g rms %.3g, relative error %.2e, hash %08x", wrong || sums ? "DIFFERS" : "same", wrong, sums, worst, sqrt(rms/(bytes/4*L)), sqrt(off/rms), unsigned(hash >> 32));
            verdict[ci] = b;
        }
    }
    auto mid = [](std::vector<double> v) { if (v.empty()) return 0.; std::sort(v.begin(), v.end()); return v[v.size()/2]; };
    auto low = [](const std::vector<double> & v) { return v.empty() ? 0. : *std::min_element(v.begin(), v.end()); };
    printf("%-26s %7s %7s %7s %7s | %7s %7s | %7s  (median ms per layer | best)\n", "layout", "map", "glu", "down", "3 parts", "reduce", "all", "all");
    for (size_t i = 0; i < configs.size(); ++i)
        printf("%-26s %7.3f %7.3f %7.3f %7.3f | %7.3f %7.3f | %7.3f  %s\n", configs[i].name.c_str(), mid(t[i][0]), mid(t[i][1]), mid(t[i][2]), mid(t[i][3]), mid(t[i][4]), mid(t[i][5]), low(t[i][5]), verdict[i].c_str());
} }
