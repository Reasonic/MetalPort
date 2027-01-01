#include "lanes.h"
#include "engine.h"
#include <cstdio>
#include <cstdlib>
#include <pthread/qos.h>
#include <time.h>

namespace core {

static double now() { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW))*1e-9; }

Lane::Lane(id<MTLDevice> device) : count([device newSharedEvent]), thread([this] { run(); }) {}
Lane::~Lane() {
    { std::lock_guard hold(lock); stop = true; }
    news.notify_all();
    thread.join();
}
uint64_t Lane::add(id<MTLSharedEvent> gate, uint64_t after, std::string name, std::function<void()> work, id<MTLSharedEvent> also, uint64_t also_after) {
    uint64_t number;
    { std::lock_guard hold(lock); number = ++last; jobs.push_back({gate, also, after, also_after, number, std::move(name), std::move(work)}); }
    news.notify_all();
    return number;
}
void Lane::finish() {
    std::unique_lock hold(lock);
    news.wait(hold, [&] { return ended == last; });
}
void Lane::run() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) @autoreleasepool {
        Job job;
        {
            std::unique_lock hold(lock);
            news.wait(hold, [&] { return stop || !jobs.empty(); });
            if (jobs.empty()) return;
            job = std::move(jobs.front());
            jobs.pop_front();
        }
        // Look for 20 ms before sleeping: longer than any gap inside a prompt. With 0.2 ms the system slowed the processor down between the jobs, and the Neural Engine's
        // and the processor's own work took 1.5 to 2 times as long: 190 tokens of Muse 820 to 1,090 ms instead of 610 (M4 Max). CORE_LOOK=ms: another time, for trials
        static const double look = getenv("CORE_LOOK") ? atof(getenv("CORE_LOOK"))*1e-3 : 2e-2;
        const double ready = now();
        const auto came = [&](id<MTLSharedEvent> gate, uint64_t after) {
            for (const double since = now(); gate.signaledValue < after;) {
                if (stop) return false;
                if (now() - since > look) [gate waitUntilSignaledValue:after timeoutMS:1000];
            }
            return true;
        };
        const bool good = came(job.gate, job.after) && (!job.also || came(job.also, job.also_after));
        const double from = now();
        if (good) job.work();
        const double to = now();
        count.signaledValue = job.number;
        { std::lock_guard hold(lock); ended = job.number; times.push_back({from, to, std::move(job.name), ready}); }
        news.notify_all();
    }
}

Passes::Passes(id<MTLCommandQueue> queue, id<MTLFence> fence, Find pipeline, int ahead)
    : count([queue.device newSharedEvent]), queue(queue), fence(fence), pipeline(std::move(pipeline)), ahead(ahead) {}

void Passes::begin() { if (!buffer) buffer = [queue commandBuffer]; }
void Passes::settle() {
    const Sent s = sent.front();
    sent.pop_front();
    [s.buffer waitUntilCompleted];
    if (s.buffer.error) fail("a submission failed: %s", s.buffer.error.localizedDescription.UTF8String);
    const double from = s.buffer.GPUStartTime, to = s.buffer.GPUEndTime;
    if (to > from) times.push_back({from, to, s.what, s.at, s.buffer.kernelEndTime});
    if (!s.name.empty()) { auto & t = steps[s.name]; t.first += to - from; ++t.second; }
}
void Passes::end(bool signal) {
    begin();
    if (encoder) { [encoder updateFence:fence]; [encoder endEncoding]; }
    if (signal) [buffer encodeSignalEvent:count value:++value];
    const double at = now();
    [buffer commit];
    sent.push_back({buffer, name, waits + first + (first == last ? "" : " to " + last), at});
    waits.clear(); first.clear(); last.clear();
    buffer = nil; encoder = nil; name.clear(); open = false;
    while (int(sent.size()) > ahead) settle();
}
uint64_t Passes::give() { end(true); return value; }
void Passes::take(const Lane & lane, uint64_t number, const char * name) {
    if (encoder) end(false);        // a command buffer can only wait before its steps
    begin();
    [buffer encodeWaitForEvent:lane.count value:number];
    waits += std::string("after ") + name + ": ";
}
void Passes::finish() {
    if (buffer) end(false);
    while (!sent.empty()) settle();
}
void Passes::wait() {
    if (open) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    open = false;
}
void Passes::step(const char * what, const char * function, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const void * bytes, size_t size) {
    if (!groups.width || !groups.height || !groups.depth) return;
    begin();
    if (!encoder) {
        encoder = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [encoder waitForFence:fence];
        if (!held.empty()) [encoder useResources:held.data() count:held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
    id<MTLComputePipelineState> p = pipeline(function);
    if (p.maxTotalThreadsPerThreadgroup < threads.width*threads.height*threads.depth) fail("%s: too many threads in a group", function);
    [encoder setComputePipelineState:p];
    if (check.buffer) [encoder setBuffer:check.buffer offset:check.at atIndex:0];
    NSUInteger i = 1;
    for (const auto & s : spans) { if (s.buffer) [encoder setBuffer:s.buffer offset:s.at atIndex:i]; ++i; }
    [encoder setBytes:bytes length:size atIndex:30];
    [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    open = true;
    if (first.empty()) first = what;
    last = what;
    if (trace) { name = part + what; end(false); }
}

}  // namespace core
