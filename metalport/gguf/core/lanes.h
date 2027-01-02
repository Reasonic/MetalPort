// Work on several units of the chip at once: the GPU's submissions with cuts between them, and a lane for each other unit, a thread with a list
// of jobs in order. No model and no Core ML here: a job is a function.
//
// Each side counts. The GPU's count goes up at every cut that gives something, a lane's count with every job.
//     const auto ready = passes.give();                       // everything encoded so far is ready for others when the count reaches this
//     const auto done = lane.add(passes.count, ready, work);  // runs when it is, after the lane's earlier jobs
//     passes.take(lane, done);                                // what is encoded from here on starts after that job
// A cut ends the command buffer. Steps behind a signal inside one buffer did not run beside the processor (measured on an M2).
#pragma once
#include "core.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string_view>
#include <thread>

namespace core {

struct Lane {
    struct Time { double from, to; std::string name; double ready = 0, scheduled = 0; };      // seconds, the clock of MTLCommandBuffer's GPUStartTime
    // ready: when the lane looked for this job's start signal, or when a submission was committed. scheduled: when the system was through with that one
    explicit Lane(id<MTLDevice> device);
    ~Lane();                                    // waits for its jobs. Those whose signal has not come are dropped: after an error it never would
    // `also`: a second count to wait for
    uint64_t add(id<MTLSharedEvent> gate, uint64_t after, std::string name, std::function<void()> work, id<MTLSharedEvent> also = nil, uint64_t also_after = 0);
    void finish();                              // returns when all jobs are done
    id<MTLSharedEvent> count;
    std::vector<Time> times;                    // of each job. Read only after finish()
    void forget() { std::lock_guard hold(lock); times.clear(); }        // the times so far. A job may still run
private:
    struct Job { id<MTLSharedEvent> gate, also; uint64_t after, also_after, number; std::string name; std::function<void()> work; };
    void run();
    std::deque<Job> jobs;
    std::mutex lock;
    std::condition_variable news;
    uint64_t last = 0, ended = 0;
    std::atomic<bool> stop{false};
    std::thread thread;                         // the last member: it uses all others. Has a pool for each job. The engine's own queues empty theirs behind each block
};

// The GPU's submissions of one prompt, in order. Each one waits for the engine's fence and updates it, so they don't overlap and no memory has to be tracked.
struct Passes {
    using Find = std::function<id<MTLComputePipelineState>(std::string_view)>;
    Passes(id<MTLCommandQueue> queue, id<MTLFence> fence, Find pipeline, int ahead);
    // Buffers: 0 is `check`, if there is one, 1 to n the spans in this order, 30 the bytes, as in core.h's Encoder.
    void step(const char * name, const char * function, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const void * bytes, size_t size);
    template<class A> void step(const char * name, const char * function, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const A & a) { step(name, function, spans, groups, threads, &a, sizeof(a)); }
    void wait();                                // later steps of this submission see everything written before
    uint64_t give();
    void take(const Lane & lane, uint64_t number, const char * name);
    void finish();                              // returns when the GPU is done. Ends the program if a submission failed
    id<MTLSharedEvent> count;
    std::vector<Lane::Time> times;              // of each submission, after finish()
    std::map<std::string, std::pair<double, int>> steps;    // with `trace`: seconds and number by name. Every step then is a submission of its own
    bool trace = false;
    std::string part;                           // with `trace`: stands before each name
    Span check;
    std::vector<id<MTLResource>> held;          // what kernels reach through addresses. To be set before the first step
private:
    void begin();
    void end(bool signal);
    void settle();
    struct Sent { id<MTLCommandBuffer> buffer; std::string name, what; double at; };
    id<MTLCommandQueue> queue;
    id<MTLFence> fence;
    Find pipeline;
    int ahead;                                  // submissions that may be under way. A stop waits for no more than these
    id<MTLCommandBuffer> buffer = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    std::deque<Sent> sent;
    std::string name, waits, first, last;       // of this submission: what it waits for, its first and its last step
    uint64_t value = 0;
    bool open = false;
};

}  // namespace core
