#include "resident.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <time.h>

namespace core {

struct Resident::State {
    id<MTLDevice> device;
    dispatch_queue_t queue = dispatch_queue_create("core.resident", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
    NSMutableArray * sets = [NSMutableArray new];       // this and held only on the queue
    bool held = false;
    std::atomic<bool> wanted{false};                    // asked for, and somebody watches for the end
    std::atomic<uint64_t> last{0};                      // when work was sent, in ns
    double idle() const { const int64_t last_work = int64_t(last); return double(int64_t(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) - last_work)*1e-9; }       // may be below 0: another thread sends work meanwhile
    bool gone = false;                                  // the owner is. Only on the queue
    std::atomic<bool> renew{!getenv("CORE_RENEW") || atoi(getenv("CORE_RENEW"))};
    id<MTLCommandQueue> work;
    std::atomic<uint64_t> times{0}, processor{0}, whole{0};
    static void watch(std::shared_ptr<State> s);       // by value: a block keeps a reference as a reference, and this one outlives its caller
};

double Resident::keep() {
    static const double s = getenv("CORE_KEEP") ? atof(getenv("CORE_KEEP")) : 180;
    return s;
}
static void end_all(NSArray * sets) { if (@available(macOS 15, *)) for (id<MTLResidencySet> set in sets) [set endResidency]; }

Resident::Resident(id<MTLDevice> device, id<MTLCommandQueue> queue) : state(std::make_shared<State>()) {
    state->device = device;
    if (getenv("CORE_QUEUE_SETS") && atoi(getenv("CORE_QUEUE_SETS"))) state->work = queue;
}
void Resident::renew(bool on) { state->renew = on; }
Resident::Cost Resident::cost() const { return {state->times, state->processor, state->whole}; }
Resident::~Resident() {
    const auto s = state;       // what still watches holds the state too, so it must not hold the weights any longer
    dispatch_sync(s->queue, ^{ if (s->held) end_all(s->sets); s->held = false; s->gone = true;
        if (@available(macOS 15, *)) for (id<MTLResidencySet> set in s->sets) [s->work removeResidencySet:set];
        [s->sets removeAllObjects]; });
}
void Resident::add(const std::vector<id<MTLBuffer>> & together) {
    if (@available(macOS 15, *)) {
        if (keep() <= 0) return;
        id<MTLResidencySet> set = [state->device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        if (!set) return;
        for (id<MTLBuffer> b : together) if (b) [set addAllocation:b];
        [set commit];
        const auto s = state;
        dispatch_sync(s->queue, ^{ [s->sets addObject:set]; [s->work addResidencySet:set]; if (s->held) [set requestResidency]; });
    }
}
static uint64_t now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
// On the queue: twice a second asks for everything again, and ends when `keep` seconds have passed since the last work
void Resident::State::watch(std::shared_ptr<State> s) {
    const double left = keep() - s->idle();
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, int64_t(std::clamp(left, 0.001, 0.5)*1e9)), s->queue, ^{
        if (s->gone) return;
        const auto works = [&] { return s->idle() < keep(); };
        if (!works()) {
            s->wanted = false;              // work from here on asks anew
            if (works() && !s->wanted.exchange(true)) return watch(s);
            if (works()) return;            // that work was quicker and watches itself
            end_all(s->sets); s->held = false;
            return;
        }
        if (s->renew) {
            const uint64_t from = now(), busy = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
            if (@available(macOS 15, *)) for (id<MTLResidencySet> set in s->sets) [set requestResidency];
            s->processor += clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - busy; s->whole += now() - from; ++s->times;
        }
        watch(s);
    });
}
void Resident::touch() {
    state->last = now();
    if (keep() <= 0 || state->wanted.exchange(true)) return;
    const auto s = state;
    if (@available(macOS 15, *)) dispatch_async(s->queue, ^{
        if (!s->held) for (id<MTLResidencySet> set in s->sets) [set requestResidency];
        s->held = true;
        State::watch(s);
    });
}
void Resident::wait() { dispatch_sync(state->queue, ^{}); }

}  // namespace core
