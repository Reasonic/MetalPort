#include "resident.h"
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
    static void watch(std::shared_ptr<State> s, double seconds);       // by value: a block keeps a reference as a reference, and this one outlives its caller
};

double Resident::keep() {
    static const double s = getenv("CORE_KEEP") ? atof(getenv("CORE_KEEP")) : 180;
    return s;
}
static void end_all(NSArray * sets) { if (@available(macOS 15, *)) for (id<MTLResidencySet> set in sets) [set endResidency]; }

Resident::Resident(id<MTLDevice> device) : state(std::make_shared<State>()) { state->device = device; }
Resident::~Resident() {
    const auto s = state;       // what still watches holds the state too, so it must not hold the weights any longer
    dispatch_sync(s->queue, ^{ if (s->held) end_all(s->sets); s->held = false; [s->sets removeAllObjects]; });
}
void Resident::add(const std::vector<id<MTLBuffer>> & together) {
    if (@available(macOS 15, *)) {
        if (keep() <= 0) return;
        id<MTLResidencySet> set = [state->device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        if (!set) return;
        for (id<MTLBuffer> b : together) if (b) [set addAllocation:b];
        [set commit];
        const auto s = state;
        dispatch_sync(s->queue, ^{ [s->sets addObject:set]; if (s->held) [set requestResidency]; });
    }
}
static uint64_t now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
// On the queue: looks again when `keep` seconds have passed since the last work, and ends if there was none
void Resident::State::watch(std::shared_ptr<State> s, double seconds) {
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, int64_t(seconds*1e9)), s->queue, ^{
        s->wanted = false;              // work from here on asks anew
        const double idle = double(now() - s->last)*1e-9;
        if (idle < keep() && !s->wanted.exchange(true)) return watch(s, keep() - idle);
        if (idle < keep()) return;      // that work was quicker and watches itself
        end_all(s->sets); s->held = false;
    });
}
void Resident::touch() {
    state->last = now();
    if (keep() <= 0 || state->wanted.exchange(true)) return;
    const auto s = state;
    if (@available(macOS 15, *)) dispatch_async(s->queue, ^{
        if (!s->held) for (id<MTLResidencySet> set in s->sets) [set requestResidency];
        s->held = true;
        State::watch(s, keep());
    });
}
void Resident::wait() { dispatch_sync(state->queue, ^{}); }

}  // namespace core
