// t_signal: what a signal in the middle of a submission costs, for rows that only the processor can fetch (Qwen4's n-gram table).
// A round reads `GB` in 40 layers of 12 steps, like a check, and every round is sent while the one before still runs. Ways:
//   one      a submission has one encoder, nobody waits. The fastest possible
//   split    its last layer has its own encoder
//   signal   before its last layer the chip signals, the processor answers after `us` microseconds, and the next submission waits for the answer
//   wait     a submission signals at its end, and the next one waits for the answer in its middle, behind its first layer
//   cut      the processor waits for the end of a submission before it sends the next one
// t_signal [GB a round] [rounds] [turns]
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <mach/mach_time.h>
#include <pthread.h>

static double now() { static mach_timebase_info_data_t t = [] { mach_timebase_info_data_t x; mach_timebase_info(&x); return x; }(); return double(mach_absolute_time())*t.numer/t.denom*1e-6; }
static const char * source = R"(
#include <metal_stdlib>
using namespace metal;
kernel void reader(device const float4 * x [[buffer(0)]], device float * out [[buffer(1)]], constant uint & from [[buffer(2)]], uint g [[threadgroup_position_in_grid]], uint id [[thread_index_in_threadgroup]]) {
    float4 sum = 0;
    device const float4 * y = x + from + g*4096 + id;       // 64 KB a group
    for (int i = 0; i < 32; ++i) sum += y[i*128];
    const float s = simd_sum(sum.x + sum.y + sum.z + sum.w);
    if (id == 0) out[g] = s;
})";

int main(int argc, char ** argv) { @autoreleasepool {
    const double gb = argc > 1 ? atof(argv[1]) : 2.2;
    const int rounds = argc > 2 ? atoi(argv[2]) : 60, turns = argc > 3 ? atoi(argv[3]) : 3, LAYERS = 40, STEPS = 12;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSError * error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:@(source) options:nil error:&error];
    if (!library) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
    id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reader"] error:&error];
    const size_t groups = size_t(gb*1e9/LAYERS/STEPS/65536), step = groups*65536, size = step*LAYERS*STEPS;
    id<MTLBuffer> big = [device newBufferWithLength:size options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked], out = [device newBufferWithLength:groups*4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!pipe || !big) { fprintf(stderr, "no memory or kernel\n"); return 1; }
    for (size_t i = 0; i < size; i += 4096) ((float *) ((char *) big.contents + i))[0] = float(i%7);
    id<MTLFence> fence = [device newFence];
    id<MTLSharedEvent> ready = [device newSharedEvent], answer = [device newSharedEvent];
    uint64_t told = 0;
    auto layer = [&](id<MTLComputeCommandEncoder> e, int n) {
        for (int s = 0; s < STEPS; ++s) {
            const uint32_t from = uint32_t((size_t(n)*STEPS + s)*step/16);
            [e setBytes:&from length:4 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    };
    auto open = [&](id<MTLCommandBuffer> b) {
        id<MTLComputeCommandEncoder> e = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [e waitForFence:fence]; [e setComputePipelineState:pipe]; [e setBuffer:big offset:0 atIndex:0]; [e setBuffer:out offset:0 atIndex:1];
        return e;
    };
    auto close = [&](id<MTLComputeCommandEncoder> e) { [e updateFence:fence]; [e endEncoding]; };
    struct Way { const char * name; int kind; double us; };
    const Way ways[] = {{"one", 0, 0}, {"split", 1, 0}, {"signal, answer at once", 2, 0}, {"signal, answer after 100 us", 2, 100}, {"signal, answer after 300 us", 2, 300}, {"wait, answer at once", 4, 0}, {"wait, answer after 100 us", 4, 100}, {"wait, answer after 300 us", 4, 300}, {"cut", 3, 0}};
    std::vector<std::vector<double>> times(std::size(ways));
    for (int turn = 0; turn < turns; ++turn) for (size_t w = 0; w < std::size(ways); ++w) {
        const Way & way = ways[turn%2 ? std::size(ways) - 1 - w : w];
        const uint64_t base = told;
        std::thread helper;
        const bool asks = way.kind == 2 || way.kind == 4;
        if (asks) helper = std::thread([&, base] {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            for (int r = 1; r <= rounds; ++r) { while (ready.signaledValue < base + uint64_t(r)) __builtin_arm_yield(); const double t = now(); while (now() - t < way.us*1e-3) __builtin_arm_yield(); answer.signaledValue = base + uint64_t(r); }
        });
        if (asks) told += uint64_t(rounds);
        const double start = now();
        std::vector<id<MTLCommandBuffer>> sent;
        for (int r = 0; r < rounds; ++r) {
            id<MTLCommandBuffer> b = [queue commandBufferWithUnretainedReferences];
            if (way.kind == 2 && r) [b encodeWaitForEvent:answer value:base + uint64_t(r)];
            auto e = open(b);
            for (int n = 0; n < LAYERS - 1; ++n) {
                if (way.kind == 4 && n == 1) { close(e); if (r) [b encodeWaitForEvent:answer value:base + uint64_t(r)]; e = open(b); }
                layer(e, n);
            }
            if (way.kind == 1 || way.kind == 2) { close(e); if (way.kind == 2) [b encodeSignalEvent:ready value:base + uint64_t(r) + 1]; e = open(b); }
            layer(e, LAYERS - 1);
            close(e);
            if (way.kind == 4) [b encodeSignalEvent:ready value:base + uint64_t(r) + 1];
            [b commit];
            sent.push_back(b);
            if (way.kind == 3) [b waitUntilCompleted]; else if (r) [sent[size_t(r) - 1] waitUntilCompleted];        // at most two are on their way
        }
        [sent.back() waitUntilCompleted];
        const double ms = (now() - start)/rounds;
        if (helper.joinable()) helper.join();
        for (auto b : sent) if (b.error) { fprintf(stderr, "%s\n", b.error.localizedDescription.UTF8String); return 1; }
        times[size_t(&way - ways)].push_back(ms);
    }
    auto middle = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; };
    printf("%s: %.2f GB a round, %d rounds, %d turns\n", device.name.UTF8String, size*1e-9, rounds, turns);
    const double base = middle(times[0]);
    for (size_t w = 0; w < std::size(ways); ++w) {
        printf("%-28s %7.3f ms a round  %+6.3f   by turn", ways[w].name, middle(times[w]), middle(times[w]) - base);
        for (double t : times[w]) printf(" %.3f", t);
        printf("\n");
    }
} }
