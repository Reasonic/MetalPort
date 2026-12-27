// Model-free: what one CPU round trip between two small GPU graphs costs, by signalling method.
// Every method runs the same chain of equal GPU jobs. Cost = (wall - pure GPU chain) / links.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <functional>
#include <vector>
static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3; }   // microseconds
static const char * SRC = R"(
#include <metal_stdlib>
using namespace metal;
kernel void burn(device float * out [[buffer(0)]], constant uint & n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float x = out[i] + 1e-3f*i;
    for (uint k = 0; k < n; ++k) x = fma(x, 0.999f, 0.001f);
    out[i] = x;
}
kernel void mark(device atomic_uint * flag [[buffer(0)]], constant uint & v [[buffer(1)]]) { atomic_store_explicit(flag, v, memory_order_relaxed); }
)";
int main(int argc, char ** argv) { @autoreleasepool {
    const int links = argc > 1 ? atoi(argv[1]) : 100, rounds = argc > 2 ? atoi(argv[2]) : 7;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError * err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:nil error:&err];
    if (!lib) { printf("%s\n", err.description.UTF8String); return 1; }
    auto pipe = [&](NSString * n) { NSError * e = nil; return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&e]; };
    id<MTLComputePipelineState> burn = pipe(@"burn"), mark = pipe(@"mark");
    const uint threads = 1u << 18;
    id<MTLBuffer> data = [dev newBufferWithLength:threads*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> flag = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
    id<MTLBuffer> big = [dev newBufferWithLength:1<<22 options:MTLResourceStorageModeShared], big2 = [dev newBufferWithLength:1<<22 options:MTLResourceStorageModeShared];
    memset(data.contents, 0, threads*4); memset(flag.contents, 0, 16384);
    auto * seen = (std::atomic<uint> *) flag.contents;
    id<MTLSharedEvent> ev = [dev newSharedEvent], go = [dev newSharedEvent];
    uint loops = 1000, serial = 0; uint64_t tick = 0;
    auto encode = [&](id<MTLCommandBuffer> cb, bool stamp) {
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:burn]; [e setBuffer:data offset:0 atIndex:0]; [e setBytes:&loops length:4 atIndex:1];
        [e dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        if (stamp) {
            ++serial;
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [e setComputePipelineState:mark]; [e setBuffer:flag offset:0 atIndex:0]; [e setBytes:&serial length:4 atIndex:1];
            [e dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        }
        [e endEncoding];
    };
    for (int i = 0; i < 12; ++i) {   // aim at 500 us, about one draft step
        auto cb = [q commandBuffer]; encode(cb, false); [cb commit]; [cb waitUntilCompleted];
        double us = (cb.GPUEndTime - cb.GPUStartTime)*1e6; if (i > 3) loops = std::clamp<uint>(loops*500/us, 10, 1u<<24);
    }
    struct Way { const char * name; std::function<void()> run; };
    id<MTLCommandBuffer> last = nil;
    auto simple = [&](std::function<void(id<MTLCommandBuffer>)> wait, bool stamp, bool event) {
        for (int i = 0; i < links; ++i) { @autoreleasepool {
            auto cb = [q commandBufferWithUnretainedReferences]; encode(cb, stamp);
            if (event) [cb encodeSignalEvent:ev value:++tick];
            [cb commit]; wait(cb); last = cb;
        } }
    };
    std::vector<Way> ways = {
        {"queued ahead, no CPU", [&]{ simple([](id){}, false, false); }},
        {"queued ahead, plus two copy buffers", [&]{ for (int i = 0; i < links; ++i) { @autoreleasepool {
            auto cb = [q commandBufferWithUnretainedReferences]; encode(cb, false); [cb commit];
            for (int k = 0; k < 2; ++k) { auto b = [q commandBuffer]; auto e = [b blitCommandEncoder];
                [e copyFromBuffer:big sourceOffset:0 toBuffer:big2 destinationOffset:0 size:k ? 32768 : 993280]; [e endEncoding]; [b commit]; last = b; }
        } } }},
        {"waitUntilCompleted", [&]{ simple([](id<MTLCommandBuffer> cb){ [cb waitUntilCompleted]; }, false, false); }},
        {"waitUntilCompleted after two copy buffers", [&]{ for (int i = 0; i < links; ++i) { @autoreleasepool {
            auto cb = [q commandBufferWithUnretainedReferences]; encode(cb, false); [cb commit];
            for (int k = 0; k < 2; ++k) { auto b = [q commandBuffer]; auto e = [b blitCommandEncoder];
                [e copyFromBuffer:big sourceOffset:0 toBuffer:big2 destinationOffset:0 size:k ? 32768 : 993280]; [e endEncoding]; [b commit]; last = b; }
            [last waitUntilCompleted];
        } } }},
        {"spin on status", [&]{ simple([](id<MTLCommandBuffer> cb){ while (cb.status < MTLCommandBufferStatusCompleted) {} }, false, false); }},
        {"spin on shared event", [&]{ simple([&](id){ while (ev.signaledValue < tick) {} }, false, true); }},
        {"spin on shared memory", [&]{ simple([&](id){ while (seen->load(std::memory_order_acquire) != serial) {} }, true, false); }},
        {"memory flag, next one committed and held by event", [&]{
            id<MTLCommandBuffer> next = nil; uint want = 0;
            for (int i = 0; i <= links; ++i) { @autoreleasepool {
                id<MTLCommandBuffer> cb = nil; uint mine = 0;
                if (i < links) { cb = [q commandBuffer]; [cb encodeWaitForEvent:go value:tick + 1]; encode(cb, true); mine = serial; [cb commit]; last = cb; }
                if (next || i == links) while (seen->load(std::memory_order_acquire) != want) {}
                if (i < links) go.signaledValue = ++tick;
                next = cb; want = mine;
            } } }},
        {"event flag, next one committed and held by event", [&]{
            uint64_t done = 0;
            for (int i = 0; i <= links; ++i) { @autoreleasepool {
                id<MTLCommandBuffer> cb = nil; uint64_t start = tick + 1, end = tick + 2;
                if (i < links) { cb = [q commandBuffer]; [cb encodeWaitForEvent:go value:start]; encode(cb, false); [cb encodeSignalEvent:ev value:end]; [cb commit]; last = cb; tick += 2; }
                while (ev.signaledValue < done) {}
                if (i < links) { go.signaledValue = start; done = end; }
            } } }},
    };
    std::vector<std::vector<double>> got(ways.size());
    for (int r = 0; r < rounds; ++r) for (size_t j = 0; j < ways.size(); ++j) {
        size_t k = (j + r) % ways.size();
        double t = now(); ways[k].run(); [last waitUntilCompleted]; got[k].push_back((now() - t)/links);
    }
    double base = 0;
    printf("%s, links %d, rounds %d, loops %u\n", dev.name.UTF8String, links, rounds, loops);
    for (size_t k = 0; k < ways.size(); ++k) {
        auto v = got[k]; std::sort(v.begin(), v.end()); double m = v[v.size()/2]; if (!k) base = m;
        printf("%-52s %8.1f us per link, extra %7.1f  (min %.1f max %.1f)\n", ways[k].name, m, m - base, v.front(), v.back());
    }
} }
