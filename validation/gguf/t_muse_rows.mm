// Time and score bits of the few-row kernels for one large product: build_t_muse_rows on chips without the matrix unit,
// build_t_muse_few (its kernels are listed as "matrix unit") on chips with it.
// usage: t_muse_rows SHADER.metal compile | TYPE K M [ROWS,ROWS... [PARTS OF NAMES...]]     TYPE is iq2_xxs, q4_K, q5_K, q6_K or q8_0. Uses the GPU for some seconds.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
struct Args { int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03; int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13; int32_t ne0, ne1; int16_t r2, r3; };
constexpr int BASE = 2300;      // FC_MUL_MV_MMA

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    const bool only = !strcmp(argv[2], "compile");
    if (!only && argc < 5) return 2;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError * e = nil;
    NSString * shader = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&e];
    MTLCompileOptions * o = [MTLCompileOptions new];
    const bool unit = [shader containsString:@"kernel_mp_few"];         // build_t_muse_few: kernels for the matrix unit
    if (unit) o.preprocessorMacros = @{@"GGML_METAL_HAS_TENSOR": @"1", @"GGML_METAL_HAS_BF16": @"1"};
    id<MTLLibrary> lib = [d newLibraryWithSource:shader options:o error:&e];
    if (!lib) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
    const int row_length = only ? 6656 : atoi(argv[3]);     // the Q5_K kernel is compiled for one row length
    std::map<std::string, id<MTLComputePipelineState>> made;
    auto pipe = [&](const std::string & name, int groups) {
        auto & at = made[name + "/" + std::to_string(groups)];
        if (at) return at;
        MTLFunctionConstantValues * v = [MTLFunctionConstantValues new];
        const short nsg = groups, one = 1; const int width = name.find("q5_K") != std::string::npos || (name.find("q8_0") != std::string::npos && name.back() == '1') ? row_length : 0; const bool no = false; NSError * x = nil;
        [v setConstantValue:&nsg type:MTLDataTypeShort atIndex:BASE];
        for (int c = 1; c < 4; ++c) [v setConstantValue:&one type:MTLDataTypeShort atIndex:BASE + c];
        [v setConstantValue:&width type:MTLDataTypeInt atIndex:BASE + 4]; [v setConstantValue:&no type:MTLDataTypeBool atIndex:BASE + 5];
        id<MTLFunction> f = name.find("mp_few") != std::string::npos ? [lib newFunctionWithName:@(name.c_str())] : [lib newFunctionWithName:@(name.c_str()) constantValues:v error:&x];
        at = f ? [d newComputePipelineStateWithFunction:f error:&x] : nil;
        if (!at) { printf("%s: %s\n", name.c_str(), x.localizedDescription.UTF8String); exit(1); }
        return at;
    };
    std::vector<std::string> own;
    for (NSString * n in lib.functionNames) if ([n hasPrefix:@"kernel_mp_rows_"]) own.push_back(n.UTF8String);
    std::sort(own.begin(), own.end());
    std::vector<std::string> few;
    for (NSString * n in lib.functionNames) if ([n hasPrefix:@"kernel_mp_few_"]) few.push_back(n.UTF8String);
    if (argc > 6) few.erase(std::remove_if(few.begin(), few.end(), [&](auto & n) { return std::none_of(argv + 6, argv + argc, [&](const char * part) { return n.find(part) != std::string::npos; }); }), few.end());
    if (only) { own.insert(own.end(), few.begin(), few.end()); for (const char * t : {"iq2_xxs", "q4_K", "q5_K", "q6_K", "q8_0"}) for (int rt : {1, 2}) for (int nt : {1, 2, 4}) own.push_back(std::string("kernel_mul_mv_mma_") + t + "_f32_nt" + std::to_string(nt) + "_rt" + std::to_string(rt));
        for (auto & n : own) printf("%s threads %lu\n", n.c_str(), (unsigned long) pipe(n, 8).maxTotalThreadsPerThreadgroup); return 0; }

    const std::string type = argv[2];
    const int K = atoi(argv[3]), M = atoi(argv[4]);
    std::vector<int> counts;
    std::stringstream list(argc > 5 ? argv[5] : "4,8,9,12,16");
    for (std::string s; std::getline(list, s, ',');) counts.push_back(atoi(s.c_str()));
    struct Layout { size_t weights, bytes, scale; int halves; };     // where the block keeps its FP16 scales
    const std::map<std::string, Layout> layouts = {{"iq2_xxs", {256, 66, 0, 1}}, {"q4_K", {256, 144, 0, 2}}, {"q5_K", {256, 176, 0, 2}}, {"q6_K", {256, 210, 208, 1}}, {"q8_0", {32, 34, 0, 1}}};
    const Layout form = layouts.at(type);
    const size_t block = form.bytes, row = K/form.weights*block;
    std::mt19937 rng(3); std::normal_distribution<float> normal;
    auto buf = [&](size_t n) { return [d newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    id<MTLBuffer> w = buf(row*M), x = buf(size_t(K)*16*4), out = buf(size_t(M)*16*4), codes = buf(size_t(K)*32), steps = buf(64), sums = buf(size_t(K)/256*16*8), scales = buf(size_t(M)*4);
    for (size_t i = 0; i + 4 <= w.length; i += 4) { const uint32_t v = rng(); memcpy((char *) w.contents + i, &v, 4); }
    for (size_t i = 0; i < w.length; i += block) { const __fp16 s[2] = {0.002f, 0.015f};
        memcpy((char *) w.contents + i + form.scale, s, form.halves*2);
        if (type != "q4_K") continue;       // here the eight groups of a block share a scale and a minimum, as in the published file
        auto * b = (uint8_t *) w.contents + i + 4; const int one = 1 + rng()%3;
        memset(b, one, 8); memset(b + 8, one*17, 4);
    }
    for (int i = 0; i < K*16; ++i) ((float *) x.contents)[i] = normal(rng);
    id<MTLCommandQueue> q = [d newCommandQueue];
    const int nsg0 = M <= 64 ? 32 : M <= 6144 ? 16 : 8;     // the choice of llama.cpp b13044 for this shape
    struct Try { std::string name, what; int nt, rt; };
    for (int N : counts) {
        const int rt0 = N > 8 ? 2 : 1;
        int nt0 = 4; while (nt0 > 1 && nt0 > std::min(16384/(nsg0*rt0*256), M/1024)) nt0 /= 2;
        std::vector<Try> tries;
        auto stock = [&](int nt, int rt, const char * what) { tries.push_back({"kernel_mul_mv_mma_" + type + "_f32_nt" + std::to_string(nt) + "_rt" + std::to_string(rt), what, nt, rt}); };
        stock(nt0, rt0, "stock");
        for (int rt : {1, 2}) for (int nt : {1, 2, 4}) if (argc <= 6 && rt <= rt0 && nt*rt*nsg0*256 <= 32768 && !(rt == rt0 && nt == nt0)) stock(nt, rt, "other tiles");
        for (auto & n : own) {
            const int nt = n[n.size() - 5] - '0', rt = n.back() - '0';       // ..._nt2_rt1
            if (n.find(type) != std::string::npos && rt == rt0 && nt*rt*nsg0*256 <= 32768) tries.push_back({n, "own", nt, rt});
        }
        for (auto & n : few) if (n.find(type) != std::string::npos) { const int tokens = atoi(n.c_str() + n.rfind('_') + 1); if (tokens >= N || tokens == 16) tries.push_back({n, "matrix unit", 0, tokens}); }
        std::vector<float> bits;
        std::vector<double> times(tries.size(), 1e9); std::vector<std::string> notes(tries.size());
        for (int turn = 0; turn < (M > 100000 ? 5 : 12); ++turn) for (size_t i = 0; i < tries.size(); ++i) {
            auto & t = tries[i];
            int nsg = nsg0; auto p = pipe(t.name, nsg);
            while (t.nt && nsg > 1 && p.maxTotalThreadsPerThreadgroup < size_t(nsg)*32) p = pipe(t.name, nsg /= 2);
            Args a = {K, M, 1, 0, row, row*M, row*M, K, N, 1, 4, uint64_t(K)*4, uint64_t(K)*4*N, uint64_t(K)*4*N, M, N, 1, 1};
            memset(out.contents, 0, out.length);
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            const size_t form = t.name.find("_r32g"), form64 = t.name.find("_r64g"), named = std::min(form, form64);
            const bool half = t.name.find("_half_") != std::string::npos;
            const int tile = named == std::string::npos ? 64 : atoi(t.name.c_str() + named + 2), groups = named == std::string::npos ? 4 : t.name[named + 5] - '0';
            const bool plus = t.name.find("_int4_") != std::string::npos, digits = plus || t.name.find("_int8_") != std::string::npos;
            if (digits && !turn) {      // the scales of whole rows never change, so they are not timed
                id<MTLCommandBuffer> first = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [first computeCommandEncoder];
                const int dims[4] = {K, M, N, 0};
                [e setComputePipelineState:pipe("kernel_mp_flat_rows_1", 8)]; [e setBytes:dims length:16 atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBuffer:scales offset:0 atIndex:2];
                [e dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [e endEncoding]; [first commit]; [first waitUntilCompleted];
            }
            for (int again = 0; again < 3; ++again) {
                if (half) {
                    const int dims[4] = {K, M, N, 0};
                    [enc setComputePipelineState:pipe("kernel_mp_halves", 8)]; [enc setBytes:dims length:16 atIndex:0];
                    [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:codes offset:0 atIndex:2]; [enc setBuffer:sums offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(K/256, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setComputePipelineState:p]; [enc setBytes:dims length:16 atIndex:0];
                    [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:codes offset:0 atIndex:2]; [enc setBuffer:sums offset:0 atIndex:3]; [enc setBuffer:out offset:0 atIndex:4];
                    [enc setThreadgroupMemoryLength:tile*t.rt*4 atIndex:0]; [enc setThreadgroupMemoryLength:tile*64 atIndex:1]; [enc setThreadgroupMemoryLength:t.rt*32 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, (M + tile - 1)/tile, 1) threadsPerThreadgroup:MTLSizeMake(32*groups, 1, 1)];
                    continue;
                }
                if (digits) {
                    const int dims[4] = {K, M, N, t.rt};
                    [enc setComputePipelineState:pipe(plus ? "kernel_mp_digits_plus" : "kernel_mp_digits", 8)]; [enc setBytes:dims length:16 atIndex:0];
                    [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:codes offset:0 atIndex:2]; [enc setBuffer:steps offset:0 atIndex:3]; [enc setBuffer:sums offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc setComputePipelineState:p]; [enc setBytes:dims length:16 atIndex:0];
                    [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:codes offset:0 atIndex:2]; [enc setBuffer:steps offset:0 atIndex:3]; [enc setBuffer:out offset:0 atIndex:4];
                    [enc setBuffer:scales offset:0 atIndex:5]; [enc setBuffer:sums offset:0 atIndex:6];
                    [enc setThreadgroupMemoryLength:256*tile atIndex:0]; [enc setThreadgroupMemoryLength:512 atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(1, (M + tile - 1)/tile, 1) threadsPerThreadgroup:MTLSizeMake(32*groups, 1, 1)];
                    continue;
                }
                if (!t.nt) {
                    const int dims[4] = {K, M, N, 0};
                    [enc setComputePipelineState:p]; [enc setBytes:dims length:16 atIndex:0];
                    [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:x offset:0 atIndex:2]; [enc setBuffer:out offset:0 atIndex:3];
                    [enc setThreadgroupMemoryLength:16384 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((N + t.rt - 1)/t.rt, (M + 63)/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    continue;
                }
                [enc setComputePipelineState:p]; [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:x offset:0 atIndex:2]; [enc setBuffer:out offset:0 atIndex:3]; [enc setBuffer:out offset:0 atIndex:4];
                [enc setThreadgroupMemoryLength:nsg*t.nt*t.rt*256 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((M + 8*t.nt - 1)/(8*t.nt), (N + 8*t.rt - 1)/(8*t.rt), 1) threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { printf("%s\n", cb.error.localizedDescription.UTF8String); return 1; }
            times[i] = std::min(times[i], (cb.GPUEndTime - cb.GPUStartTime)/3*1e3);
            const float * got = (const float *) out.contents; const size_t size = size_t(M)*N;
            if (i == 0) bits.assign(got, got + size);
            size_t other = 0; double diff = 0, sum = 0;
            for (size_t j = 0; j < size; ++j) { other += memcmp(&got[j], &bits[j], 4) != 0; diff += double(got[j] - bits[j])*(got[j] - bits[j]); sum += double(bits[j])*bits[j]; }
            char note[200]; snprintf(note, sizeof(note), "nsg %d of %d, threads %lu, %zu of %zu bits differ, rms %.1e", nsg, nsg0, (unsigned long) p.maxTotalThreadsPerThreadgroup, other, size, std::sqrt(diff/sum));
            notes[i] = note;
        }
        for (size_t i = 0; i < tries.size(); ++i) printf("K %d M %d rows %2d %7.2f ms  %-11s %-40s rt %d  %s\n", K, M, N, times[i], tries[i].what.c_str(), tries[i].name.c_str(), tries[i].rt, notes[i].c_str());
        fflush(stdout);
    }
} }
