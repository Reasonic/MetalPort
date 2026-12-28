// Runs the kernels that t_muse_probe.py writes. usage: t_muse_probe FOLDER compile|rate|tiles
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
struct StockArgs { int32_t ne00, ne02; uint64_t nb01, nb02, nb03; int32_t ne12; uint64_t nb10, nb11, nb12, nb13; int32_t ne0, ne1; int16_t r2, r3; };

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    const std::string dir = argv[1];
    const bool only = !strcmp(argv[2], "compile"), tiles = !strcmp(argv[2], "tiles");
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    MTLCompileOptions * o = [MTLCompileOptions new];
    o.preprocessorMacros = @{@"GGML_METAL_HAS_TENSOR": @"1", @"GGML_METAL_HAS_BF16": @"1"};
    auto library = [&](const std::string & name) {
        NSError * e = nil;
        NSString * s = [NSString stringWithContentsOfFile:@((dir + "/" + name + ".metal").c_str()) encoding:NSUTF8StringEncoding error:&e];
        id<MTLLibrary> l = s ? [d newLibraryWithSource:s options:o error:&e] : nil;
        if (!l) { printf("%s: %s\n", name.c_str(), e.localizedDescription.UTF8String); exit(1); }
        return l;
    };
    auto pipe = [&](id<MTLLibrary> l, const std::string & n, bool constants) {
        NSError * e = nil;
        MTLFunctionConstantValues * v = [MTLFunctionConstantValues new];
        const bool no = false; const short one = 1;
        [v setConstantValue:&no type:MTLDataTypeBool atIndex:700]; [v setConstantValue:&no type:MTLDataTypeBool atIndex:701];
        for (int i = 2; i < 6; ++i) [v setConstantValue:&one type:MTLDataTypeShort atIndex:700 + i];
        id<MTLFunction> f = constants ? [l newFunctionWithName:@(n.c_str()) constantValues:v error:&e] : [l newFunctionWithName:@(n.c_str())];
        id<MTLComputePipelineState> p = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) { printf("%s: %s\n", n.c_str(), e ? e.localizedDescription.UTF8String : "no such function"); exit(1); }
        if (only) printf("%-32s threads %lu\n", n.c_str(), (unsigned long) p.maxTotalThreadsPerThreadgroup);
        return p;
    };
    struct Kernel { std::string name; int walk, memory; id<MTLComputePipelineState> inputs, p; bool stock; };
    std::vector<Kernel> kernels;
    for (const char * name : {"stock", "pair"}) for (int walk : {0, 1}) kernels.push_back({name, walk, 8192, nil, pipe(library(name + std::to_string(walk)), "kernel_mul_mm_tensor_q4_K_f32", true), true});
    for (int walk : {0, 1}) { auto l = library("wide" + std::to_string(walk)); kernels.push_back({"wide", walk, 16384, pipe(l, "kernel_mp_muse_inputs_wide", false), pipe(l, "kernel_mp_muse_matmul_wide", false), false}); }
    auto l = library("probe");
    for (std::string type : {"int8", "half", "float"}) for (std::string stage : {"unit", "inputs", "unpack", "steps", "tokens256", "tokens512"}) {
        if (!only && tiles != (stage == "unpack" || stage[0] == 't') && (tiles || stage[0] == 't')) continue;
        if (stage == "steps" && type != "int8") continue;
        auto p = pipe(l, "probe_" + type + "_" + stage, false);
        for (int walk : {0, 1}) if (!walk || stage != "unit") kernels.push_back({type + " " + stage, walk, 16384, nil, p, false});
    }
    if (only) return 0;

    id<MTLCommandQueue> q = [d newCommandQueue];
    auto buf = [&](size_t n) { id<MTLBuffer> b = [d newBufferWithLength:n options:MTLResourceStorageModeShared]; for (size_t i = 0; i < n; i += 4096) memset((char *) b.contents + i, int(i >> 12 & 63), std::min(n - i, size_t(4096))); return b; };
    const int N = 2048;
    for (auto shape : {std::pair<int, int>{6656, 19968}, {19968, 6656}}) {
        const int K = shape.first, M = shape.second;
        id<MTLBuffer> w = buf(size_t(M)*K/256*144), x = buf(size_t(N)*K*4), out = buf(size_t(N)*M*4), codes = buf(size_t(N)*K*2), steps = buf(size_t(N)*K/256*8);
        std::vector<double> best(kernels.size(), 1e9);
        for (int turn = 0; turn < 5; ++turn) for (size_t i = 0; i < kernels.size(); ++i) {
            auto & k = kernels[i];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (k.stock) {
                StockArgs a = {K, 1, uint64_t(K)/256*144, uint64_t(K)/256*144*M, uint64_t(K)/256*144*M, 1, 4, uint64_t(K)*4, uint64_t(K)*4*N, uint64_t(K)*4*N, M, N, 1, 1};
                [enc setComputePipelineState:k.p];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:x offset:0 atIndex:2]; [enc setBuffer:out offset:0 atIndex:3];
                [enc setThreadgroupMemoryLength:k.memory atIndex:0];
            } else {
                const int dims[4] = {K, M, N, k.walk};
                if (k.inputs) {
                    [enc setComputePipelineState:k.inputs];
                    [enc setBytes:dims length:16 atIndex:0];
                    [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:codes offset:0 atIndex:2]; [enc setBuffer:steps offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc setComputePipelineState:k.p];
                [enc setBytes:dims length:16 atIndex:0];
                [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:k.inputs || k.name.find("float") != 0 ? codes : x offset:0 atIndex:2];
                [enc setBuffer:steps offset:0 atIndex:3]; [enc setBuffer:out offset:0 atIndex:4];
                [enc setThreadgroupMemoryLength:k.inputs ? 1024 : 16384 atIndex:0];
                if (k.inputs) [enc setThreadgroupMemoryLength:16384 atIndex:1];
            }
            const int across = N/(k.name.find("tokens") == std::string::npos ? 128 : atoi(k.name.c_str() + k.name.size() - 3)), down = M/64;
            [enc dispatchThreadgroups:MTLSizeMake(across, down, 1) threadsPerThreadgroup:k.stock ? MTLSizeMake(32, 4, 1) : MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { printf("%s: %s\n", k.name.c_str(), cb.error.localizedDescription.UTF8String); return 1; }
            best[i] = std::min(best[i], cb.GPUEndTime - cb.GPUStartTime);
        }
        for (size_t i = 0; i < kernels.size(); ++i) printf("K %5d M %5d  %-12s %-12s %7.2f ms  %6.0f billion products/s\n", K, M, kernels[i].name.c_str(), kernels[i].walk ? "rows first" : "tokens first", best[i]*1e3, double(K)*M*N/best[i]/1e9);
    }
} }
