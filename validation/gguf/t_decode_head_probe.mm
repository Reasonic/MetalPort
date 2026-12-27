// The two-step output head against today's kernels. Synthetic weights with one planted best row per token.
// usage: probe stack.metal [rounds]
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
struct Old { int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03; int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
    int32_t ne0, ne1, nr0; int16_t r2, r3; int32_t mp_draft_rows; };
struct Args { int K, M, tokens, limit; float margin; };
static float h2f(const uint8_t * p) { __fp16 v; memcpy(&v, p, 2); return v; }
static void row_of(const uint8_t * p, int K, bool low, double * out) {
    for (int k = 0; k < K; ++k) {
        const uint8_t * b = p + k/256*210; const int i = k%256, h = i/128, s = i%128/32, j = i%32;
        const int lo = (b[64*h + 32*(s & 1) + j] >> (4*(s >> 1))) & 15, hi = (b[128 + 32*h + j] >> (2*s)) & 3;
        out[k] = double(h2f(b + 208))*(int8_t)b[192 + i/16]*(low ? hi*16 + 7.5 - 32 : (lo | hi << 4) - 32);
    }
}
int main(int argc, char ** argv) { @autoreleasepool {
    const int rounds = argc > 2 ? atoi(argv[2]) : 11, K = 2048, M = 248320, LIMIT = 65536;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    NSError * error = nil;
    MTLCompileOptions * options = [MTLCompileOptions new];
    options.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    options.preprocessorMacros = @{@"GGML_METAL_HAS_BF16": @"1", @"GGML_METAL_HAS_TENSOR": @"1"};
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error] options:options error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    std::map<std::string, id<MTLComputePipelineState>> cache;
    auto pipe = [&](const std::string & name, short nsg) {
        auto & p = cache[name];
        if (p) return p;
        MTLFunctionConstantValues * v = [MTLFunctionConstantValues new];
        const short one = 1; const bool no = false;
        [v setConstantValue:&nsg type:MTLDataTypeShort atIndex:600];
        for (int i : {602, 603, 604}) [v setConstantValue:&one type:MTLDataTypeShort atIndex:i];
        [v setConstantValue:&no type:MTLDataTypeBool atIndex:605];
        id<MTLFunction> f = [lib newFunctionWithName:@(name.c_str()) constantValues:v error:&error];
        if (f) p = [dev newComputePipelineStateWithFunction:f error:&error];
        if (!p) { fprintf(stderr, "%s: %s\n", name.c_str(), error.localizedDescription.UTF8String); exit(1); }
        return p;
    };
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    const size_t line = 8*210, size = line*M, low = size_t(M)*8*82;
    id<MTLBuffer> w = [dev newBufferWithLength:size options:MTLResourceStorageModeShared], x = [dev newBufferWithLength:K*8*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> d = [dev newBufferWithLength:size_t(M)*8*4 options:MTLResourceStorageModeShared], c = [dev newBufferWithLength:low + 256 options:MTLResourceStorageModeShared];
    uint8_t * b = (uint8_t *)w.contents;
    for (size_t i = 0; i < size; i += 4) { uint32_t v = rng(); memcpy(b + i, &v, 4); }
    for (size_t i = 0; i < size; i += 210) { const __fp16 v = 3.2e-5*(.8 + (rng()%100)/250.); memcpy(b + i + 208, &v, 2); }
    float * xf = (float *)x.contents;
    std::vector<int> planted;
    for (int t = 0; t < 8; ++t) {
        planted.push_back(rng()%LIMIT);
        std::vector<double> r(K); row_of(b + planted[t]*line, K, false, r.data());
        double n = 0; for (double v : r) n += v*v;
        for (int k = 0; k < K; ++k) xf[t*K + k] = normal(rng) + (t == 7 ? 0.08 : 0.15)*sqrt(K/n)*r[k];
    }
    std::vector<double> full(size_t(M)*8), cheap(size_t(M)*8);
    double * fp = full.data(), * cp = cheap.data();
    dispatch_apply(M, DISPATCH_APPLY_AUTO, ^(size_t r) {
        std::vector<double> v(K);
        for (int l = 0; l < 2; ++l) { row_of(b + r*line, K, l, v.data());
            for (int t = 0; t < 8; ++t) { double s = 0; for (int k = 0; k < K; ++k) s += v[k]*xf[t*K + k]; (l ? cp : fp)[size_t(t)*M + r] = s; } }
    });
    auto run = [&](void (^body)(id<MTLComputeCommandEncoder>)) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        body(e);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); exit(1); }
        return 1e6*(cb.GPUEndTime - cb.GPUStartTime);
    };
    const double copy_us = run(^(id<MTLComputeCommandEncoder> e) {
        const int dims[4] = {K, M, 0, 0};
        [e setComputePipelineState:pipe("kernel_mp_head_copy", 1)]; [e setBytes:dims length:16 atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBuffer:c offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    });
    printf("copy made in %.0f us\n", copy_us);
    auto first = [&](id<MTLComputeCommandEncoder> e, const std::string & name, int groups, Args a) {
        [e setComputePipelineState:pipe("kernel_mp_head_reset", 1)]; [e setBuffer:c offset:low + 64 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:pipe(name, groups)]; [e setBytes:&a length:sizeof a atIndex:0];
        [e setBuffer:c offset:0 atIndex:1]; [e setBuffer:x offset:0 atIndex:2]; [e setBuffer:d offset:0 atIndex:3]; [e setBuffer:c offset:low + 64 atIndex:4];
        [e setThreadgroupMemoryLength:name == "kernel_mp_head_one" ? 512 : groups*a.tokens*128 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(name == "kernel_mp_head_one" ? (M + 63)/64 : M/32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32*groups, 1, 1)];
    };
    auto second = [&](id<MTLComputeCommandEncoder> e, Args a) {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:pipe("kernel_mp_head_second", 1)]; [e setBytes:&a length:sizeof a atIndex:0]; [e setBuffer:w offset:0 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(a.limit/32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    };
    struct Arm { std::string name; int tokens, groups, kind; std::vector<double> us; std::string note; };   // kind 0 today, 1 first pass, 2 both
    std::vector<Arm> arms = {{"kernel_mul_mv_q6_K_f32", 1, 2, 0}, {"kernel_mp_head_one", 1, 2, 1}, {"kernel_mp_head_one", 1, 2, 2}};
    for (int t : {2, 4, 8}) { arms.push_back({"kernel_mp_check_q6_K_4", t, 4, 0}); for (int g : {2, 4, 8}) for (int k : {1, 2}) arms.push_back({"kernel_mp_head_tile_" + std::to_string(g), t, g, k}); }
    for (int round = -1; round < rounds; ++round) for (size_t i0 = 0; i0 < arms.size(); ++i0) {
        Arm & arm = arms[(i0 + round + 1)%arms.size()];
        const Args a{K, M, arm.tokens, arm.tokens == 1 ? LIMIT : M, arm.tokens == 1 ? 4.f : 8.f};
        if (round < 0) memset(d.contents, 0xff, d.length);
        const double us = run(^(id<MTLComputeCommandEncoder> e) {
            if (arm.kind) { first(e, arm.name, arm.groups, a); if (arm.kind == 2) second(e, a); return; }
            Old o = {}; o.ne00 = K; o.ne01 = a.limit; o.ne02 = 1; o.nb00 = 210; o.nb01 = line; o.nb02 = o.nb03 = size; o.ne10 = K; o.ne11 = a.tokens; o.ne12 = 1; o.nb10 = 4; o.nb11 = K*4;
            o.nb12 = o.nb13 = o.nb11*a.tokens; o.ne0 = a.limit; o.ne1 = a.tokens; o.nr0 = a.tokens == 1 ? 1 : 32; o.r2 = o.r3 = 1;
            [e setComputePipelineState:pipe(arm.name, arm.groups)]; [e setBytes:&o length:sizeof o atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBuffer:x offset:0 atIndex:2]; [e setBuffer:d offset:0 atIndex:3];
            [e setThreadgroupMemoryLength:arm.groups*a.tokens*128 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(a.limit/(a.tokens == 1 ? 4 : 32), 1, 1) threadsPerThreadgroup:MTLSizeMake(32*arm.groups, 1, 1)];
        });
        if (round >= 0) { arm.us.push_back(us); continue; }
        const float * v = (const float *)d.contents;
        size_t wrong = 0, reread = 0, picks = 0; double worst = 0;
        for (int t = 0; t < a.tokens; ++t) {
            const float * at = v + size_t(t)*(arm.kind ? M : a.limit); const double * f = fp + size_t(t)*M, * l = cp + size_t(t)*M;
            const double top = *std::max_element(l, l + a.limit);
            picks += std::max_element(at, at + a.limit) - at == std::max_element(f, f + a.limit) - f;
            for (int r = 0; r < M; r += 32) {
                const bool again = arm.kind == 0 || (arm.kind == 2 && r < a.limit && *std::max_element(l + r, l + r + 32) >= top - a.margin);
                reread += again && arm.kind;
                for (int k = r; k < r + 32; ++k) {
                    if (k >= a.limit) { if (arm.kind && !(at[k] == -INFINITY)) ++wrong; continue; }
                    double e = std::fabs(at[k] - (again ? f[k] : l[k]));
                    // A block right at the margin may fall on either side.
                    if (arm.kind == 2 && std::fabs(*std::max_element(l + r, l + r + 32) - (top - a.margin)) < 0.02) e = std::min(std::fabs(at[k] - f[k]), std::fabs(at[k] - l[k]));
                    if (!(e < 0.02)) ++wrong; else worst = std::max(worst, e);
                }
            }
        }
        arm.note = [NSString stringWithFormat:@"wrong %zu worst %.1e same best %zu/%d blocks reread %zu", wrong, worst, picks, a.tokens, reread].UTF8String;
    }
    for (auto & arm : arms) { std::sort(arm.us.begin(), arm.us.end());
        printf("w%d %-24s %-10s %7.1f us max %7.1f  %s\n", arm.tokens, arm.name.c_str() + 7, arm.kind == 0 ? "full" : arm.kind == 1 ? "first" : "both", arm.us[arm.us.size()/2], arm.us.back(), arm.note.c_str()); }
    return 0;
} }
