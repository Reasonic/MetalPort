// Kernels of build_t_muse on made-up Q4_K blocks whose eight groups share one scale and one minimum.
// "compile" only builds the pipelines and starts no GPU work.
// "check" compares every output with the FP64 result on small shapes. pair, walk and pairwalk must equal stock bit for bit.
// "rate" times one large product per kernel, best of five, in billions of products per second.
// "place" times stock, pairwalk and widewalk as inside a model: weights in a mapped file, other weights each time, two products at once.
// "shapes" compares every output bit of build_t_muse_prompt with stock on shapes of Muse and Qwen3.5, blocks with eight different groups.
// usage: t_muse FOLDER compile|check|rate|place|shapes      FOLDER holds one .metal file per kernel, written by t_muse_kernel.py
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
struct Block { __fp16 d, dmin; uint8_t scales[12], qs[128]; };
struct StockArgs { int32_t ne00, ne02; uint64_t nb01, nb02, nb03; int32_t ne12; uint64_t nb10, nb11, nb12, nb13; int32_t ne0, ne1; int16_t r2, r3; };
static_assert(sizeof(Block) == 144);

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    const std::string dir = argv[1], what = argv[2];
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    MTLCompileOptions * o = [MTLCompileOptions new];
    o.preprocessorMacros = @{@"GGML_METAL_HAS_TENSOR": @"1", @"GGML_METAL_HAS_BF16": @"1", @"MP_PAIR_WALK": @"1"};
    auto library = [&](const char * name) {
        NSError * e = nil;
        NSString * s = [NSString stringWithContentsOfFile:@((dir + "/" + name + ".metal").c_str()) encoding:NSUTF8StringEncoding error:&e];
        id<MTLLibrary> l = s ? [d newLibraryWithSource:s options:o error:&e] : nil;
        if (!l) { printf("%s: %s\n", name, e.localizedDescription.UTF8String); exit(1); }
        return l;
    };
    auto pipe = [&](id<MTLLibrary> l, NSString * n, MTLFunctionConstantValues * v) {
        NSError * e = nil;
        id<MTLFunction> f = v ? [l newFunctionWithName:n constantValues:v error:&e] : [l newFunctionWithName:n];
        id<MTLComputePipelineState> p = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) { printf("%s: %s\n", n.UTF8String, e ? e.localizedDescription.UTF8String : "no such function"); exit(1); }
        if (what == "compile") printf("%-34s threads %lu, threadgroup memory %lu\n", n.UTF8String, (unsigned long) p.maxTotalThreadsPerThreadgroup, (unsigned long) p.staticThreadgroupMemoryLength);
        return p;
    };
    struct Kernel { std::string name; id<MTLComputePipelineState> inputs, full, partial; };
    std::vector<Kernel> kernels;
    for (const char * name : {"stock", "pair", "walk", "pairwalk", "long"}) {
        if (!strcmp(name, "long") && what != "shapes" && what != "compile") continue;
        auto l = library(name);
        auto make = [&](bool cut) {
            MTLFunctionConstantValues * v = [MTLFunctionConstantValues new];
            const bool no = false; const short one = 1;
            [v setConstantValue:&no type:MTLDataTypeBool atIndex:700];
            [v setConstantValue:&cut type:MTLDataTypeBool atIndex:701];
            for (int i = 2; i < 6; ++i) [v setConstantValue:&one type:MTLDataTypeShort atIndex:700 + i];
            return pipe(l, @"kernel_mul_mm_tensor_q4_K_f32", v);
        };
        kernels.push_back({name, nil, make(false), make(true)});
    }
    for (const char * name : {"half", "byte", "wide", "widewalk"}) {
        auto l = library(name);
        const char * kind = strcmp(name, "widewalk") ? name : "wide";
        auto m = pipe(l, [NSString stringWithFormat:@"kernel_mp_muse_matmul_%s", kind], nil);
        kernels.push_back({name, pipe(l, [NSString stringWithFormat:@"kernel_mp_muse_inputs_%s", kind], nil), m, m});
    }
    if (what == "compile") return 0;
    if (what == "place") kernels.erase(std::remove_if(kernels.begin(), kernels.end(), [](auto & k) { return k.name != "stock" && k.name != "pairwalk" && k.name != "widewalk"; }), kernels.end());

    if (what == "shapes") kernels.erase(std::remove_if(kernels.begin(), kernels.end(), [](auto & k) { return k.name != "stock" && k.name != "long"; }), kernels.end());

    id<MTLCommandQueue> q = [d newCommandQueue];
    auto buf = [&](size_t n) { return [d newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    auto encode = [&](id<MTLComputeCommandEncoder> enc, const Kernel & k, int K, int M, int N, id<MTLBuffer> w, size_t at, id<MTLBuffer> x,
                      id<MTLBuffer> out, id<MTLBuffer> codes, id<MTLBuffer> steps) {
        const int B = K/256;
        // Within one product the order matters, also in an encoder that runs dispatches side by side.
        auto wait = [&] { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        if (!k.inputs) {
            StockArgs a = {K, 1, uint64_t(B)*144, uint64_t(B)*144*M, uint64_t(B)*144*M, 1, 4, uint64_t(K)*4, uint64_t(K)*4*N, uint64_t(K)*4*N, M, N, 1, 1};
            [enc setComputePipelineState:M%64 || N%128 ? k.partial : k.full];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:w offset:at atIndex:1]; [enc setBuffer:x offset:0 atIndex:2]; [enc setBuffer:out offset:0 atIndex:3];
            [enc setThreadgroupMemoryLength:8192 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((N + 127)/128, (M + 63)/64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            const int dims[4] = {K, M, N, 0};
            [enc setComputePipelineState:k.inputs];
            [enc setBytes:dims length:16 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:codes offset:0 atIndex:2]; [enc setBuffer:steps offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            wait();
            [enc setComputePipelineState:k.full];
            [enc setBytes:dims length:16 atIndex:0];
            [enc setBuffer:w offset:at atIndex:1]; [enc setBuffer:codes offset:0 atIndex:2]; [enc setBuffer:steps offset:0 atIndex:3]; [enc setBuffer:out offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:1024 atIndex:0];
            [enc setThreadgroupMemoryLength:k.name.find("wide") == 0 ? 16384 : 16 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((N + 127)/128, M/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    };
    auto test = [&](int K, int M, int N, bool rate) {
        const int B = K/256;
        id<MTLBuffer> w = buf(size_t(M)*B*144), x = buf(size_t(N)*K*4), out = buf(size_t(N)*M*4), codes = buf(size_t(N)*K*2), steps = buf(size_t(N)*B*8);
        auto * blocks = (Block *) w.contents;
        for (size_t i = 0; i < size_t(M)*B; ++i) {
            auto & b = blocks[i];
            b.d = 0.002f*(1 + 0.4f*std::fabs(normal(rng)));
            b.dmin = b.d*(7.5f + 1.5f*normal(rng));
            memset(b.scales, 0, 12);
            for (int j = 0; j < 8; ++j) b.scales[j] = 1;           // sub-scales 0..3 and sub-minimums 0..3
            for (int j = 8; j < 12; ++j) b.scales[j] = 1 | 1 << 4; // the other four of each
            if (rate) memset(b.qs, int(i & 255), 128);
            else for (auto & v : b.qs) { auto one = [&] { return std::clamp(int(std::lround(7.5f + 3*normal(rng))), 0, 15); }; v = one() | one() << 4; }
        }
        auto * in = (float *) x.contents;
        for (size_t i = 0; i < size_t(N)*K; ++i) in[i] = rate ? float(i%17) - 8 : normal(rng)*(i%K % 511 == 3 ? 40 : 1);
        if (!rate) memset(in, 0, 256*4);                             // one empty block
        std::vector<double> exact;
        double size = 0;
        if (!rate) {
            exact.assign(size_t(N)*M, 0);
            for (int n = 0; n < N; ++n) for (int m = 0; m < M; ++m) {
                double s = 0;
                for (int k = 0; k < K; ++k) {
                    const auto & b = blocks[size_t(m)*B + k/256];
                    const int j = k%64, c = b.qs[k%256/64*32 + j%32] >> (j < 32 ? 0 : 4) & 15;
                    s += (double(b.d)*c - double(b.dmin))*in[size_t(n)*K + k];
                }
                exact[size_t(n)*M + m] = s; size += s*s;
            }
            size = std::sqrt(size/exact.size());
        }
        std::vector<float> stock;
        for (auto & k : kernels) {
            double best = 1e9;
            for (int turn = 0; turn < (rate ? 5 : 1); ++turn) {
                memset(out.contents, 0x7f, out.length);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode(enc, k, K, M, N, w, 0, x, out, codes, steps);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { printf("%s: %s\n", k.name.c_str(), cb.error.localizedDescription.UTF8String); exit(1); }
                best = std::min(best, cb.GPUEndTime - cb.GPUStartTime);
            }
            const auto * got = (const float *) out.contents;
            if (rate) { printf("%-5s K %d M %d N %d: %.2f ms, %.0f billion products/s\n", k.name.c_str(), K, M, N, best*1e3, double(K)*M*N/best/1e9); continue; }
            double sum = 0, top = 0; size_t wild = 0;
            for (size_t i = 0; i < exact.size(); ++i) { const double e = std::fabs(got[i] - exact[i]); if (!(e < 1e30)) { ++wild; continue; } sum += e*e; top = std::max(top, e); }
            printf("%-5s K %d M %d N %d: rms error %.2e, largest %.2e of the rms output, %zu missing", k.name.c_str(), K, M, N, std::sqrt(sum/exact.size())/size, top/size, wild);
            if (k.name == "stock") stock.assign(got, got + exact.size());
            if (k.name == "pair" || k.name == "walk" || k.name == "pairwalk") { size_t other = 0; for (size_t i = 0; i < stock.size(); ++i) other += memcmp(&stock[i], got + i, 4) != 0; printf(", %zu of %zu bits differ from stock", other, stock.size()); }
            puts("");
        }
    };
    // The same product as inside a model: weights in a mapped file, other weights every time, inputs without a pattern, two at once.
    auto place = [&](int K, int M) {
        const int N = 2048, B = K/256, COPIES = 4;
        const size_t bytes = size_t(M)*B*144, page = getpagesize(), step = (bytes + page - 1)/page*page;
        const std::string path = dir + "/weights.tmp";
        id<MTLBuffer> fresh = buf(step*COPIES);
        auto * all = (uint8_t *) fresh.contents;
        for (size_t i = 0; i < step*COPIES; i += 4) *(uint32_t *)(all + i) = rng();
        for (int c = 0; c < COPIES; ++c) for (size_t i = 0; i < size_t(M)*B; ++i) {
            auto & b = *(Block *)(all + c*step + i*144); b.d = 0.002f; b.dmin = 0.015f; memset(b.scales, 1, 8); memset(b.scales + 8, 1 | 1 << 4, 4);
        }
        FILE * f = fopen(path.c_str(), "wb"); if (!f || fwrite(all, 1, step*COPIES, f) != step*COPIES) { puts("cannot write the weights"); exit(1); } fclose(f);
        const int fd = open(path.c_str(), O_RDONLY); void * map = mmap(nullptr, step*COPIES, PROT_READ, MAP_SHARED, fd, 0); close(fd); unlink(path.c_str());
        id<MTLBuffer> mapped = [d newBufferWithBytesNoCopy:map length:step*COPIES options:MTLResourceStorageModeShared deallocator:nil];
        if (map == MAP_FAILED || !mapped) { puts("cannot map the weights"); exit(1); }
        std::vector<id<MTLBuffer>> x, out; id<MTLBuffer> codes = buf(size_t(N)*K*2), codes2 = buf(size_t(N)*K*2), steps = buf(size_t(N)*B*8), steps2 = buf(size_t(N)*B*8);
        for (int i = 0; i < 2; ++i) { x.push_back(buf(size_t(N)*K*4)); out.push_back(buf(size_t(N)*M*4)); auto * v = (float *) x[i].contents; for (size_t j = 0; j < size_t(N)*K; ++j) v[j] = int32_t(rng())*0x1p-31f; }
        struct Case { const char * name; bool file, turns, both, side; };
        for (auto & c : {Case{"new buffer, same weights", 0, 0, 0, 0}, Case{"new buffer, other weights each time", 0, 1, 0, 0}, Case{"mapped file, same weights", 1, 0, 0, 0}, Case{"mapped file, other weights each time", 1, 1, 0, 0},
                         Case{"mapped file, two products in a row", 1, 1, 1, 0}, Case{"mapped file, two products side by side", 1, 1, 1, 1}}) for (auto & k : kernels) {
            std::vector<double> ms;
            for (int turn = 0; turn < 9; ++turn) {
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLBuffer> w = c.file ? mapped : fresh;
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode(enc, k, K, M, N, w, c.turns ? turn*(c.both ? 2 : 1)%COPIES*step : 0, x[0], out[0], codes, steps);
                if (c.both) { if (!c.side) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; encode(enc, k, K, M, N, w, (turn*2 + 1)%COPIES*step, x[0], out[1], codes2, steps2); }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { printf("%s: %s\n", k.name.c_str(), cb.error.localizedDescription.UTF8String); exit(1); }
                if (turn > 0) ms.push_back((cb.GPUEndTime - cb.GPUStartTime)*1e3/(c.both ? 2 : 1));
            }
            std::sort(ms.begin(), ms.end());
            printf("K %5d M %5d  %-40s %-9s median %6.2f ms for one product (best %.2f, worst %.2f)\n", K, M, c.name, k.name.c_str(), ms[ms.size()/2], ms[0], ms.back());
        }
        mapped = nil; munmap(map, step*COPIES);
    };
    if (what == "shapes") {
        const std::vector<std::pair<int, int>> shapes = {{4096, 12288}, {12288, 4096}, {4096, 8192}, {4096, 1024}, {1024, 512}, {3584, 1024}, {6656, 19968}, {19968, 6656}, {6656, 4096}, {4096, 6656}, {1024, 520}};
        size_t all = 0, wrong = 0;
        for (auto [K, M] : shapes) for (int N : {512, 600, 2048}) {
            const size_t B = K/256;
            id<MTLBuffer> w = buf(size_t(M)*B*144), x = buf(size_t(N)*K*4), out = buf(size_t(N)*M*4);
            for (size_t i = 0; i < w.length; i += 4) *(uint32_t *)((uint8_t *) w.contents + i) = rng();
            for (size_t i = 0; i < size_t(M)*B; ++i) { auto & b = ((Block *) w.contents)[i]; b.d = 0.0002f*(1 + std::fabs(normal(rng))); b.dmin = 0.0015f*(1 + std::fabs(normal(rng))); }
            for (size_t i = 0; i < size_t(N)*K; ++i) ((float *) x.contents)[i] = int32_t(rng())*0x1p-31f*(i%509 == 3 ? 40 : 1);
            std::vector<float> stock;
            for (auto & k : kernels) {
                std::vector<double> ms;
                for (int turn = 0; turn < 4; ++turn) {
                    memset(out.contents, 0x7f, out.length);
                    id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode(enc, k, K, M, N, w, 0, x, out, nil, nil);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) { printf("%s: %s\n", k.name.c_str(), cb.error.localizedDescription.UTF8String); return 1; }
                    ms.push_back((cb.GPUEndTime - cb.GPUStartTime)*1e3);
                }
                std::sort(ms.begin(), ms.end());
                const auto * got = (const float *) out.contents; const size_t size = size_t(N)*M; size_t other = 0;
                if (k.name == "stock") stock.assign(got, got + size);
                else { for (size_t i = 0; i < size; ++i) other += memcmp(&stock[i], got + i, 4) != 0; all += size; wrong += other; }
                printf("K %5d M %5d N %4d %-6s %7.2f ms (second best of 4), %zu of %zu outputs differ from stock\n", K, M, N, k.name.c_str(), ms[1], other, size);
            }
        }
        printf("all shapes: %zu of %zu outputs differ from stock\n", wrong, all);
    }
    if (what == "place") { place(19968, 6656); place(6656, 19968); }
    if (what == "check") { test(1024, 256, 128, false); test(6656, 256, 300, false); test(4096, 320, 257, false); test(1024, 576, 640, false); test(6656, 576, 640, false); test(19968, 576, 520, false); }
    if (what == "rate") { test(6656, 19968, 2048, true); test(19968, 6656, 2048, true); test(6656, 256, 2048, true); }
} }
