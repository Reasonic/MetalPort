#include "resident.h"
#include <atomic>
#include <cstdlib>

namespace core {

struct Resident::State {
    id<MTLDevice> device;
    dispatch_queue_t queue = dispatch_queue_create("core.resident", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
    NSMutableArray * sets = [NSMutableArray new];       // this and held only on the queue
    bool held = false;
    std::atomic<uint64_t> turn{0};                      // each beginning and end of work has a number
};

double Resident::keep() {
    static const double s = getenv("CORE_KEEP") ? atof(getenv("CORE_KEEP")) : 180;
    return s;
}
static void end_all(NSArray * sets) { if (@available(macOS 15, *)) for (id<MTLResidencySet> set in sets) [set endResidency]; }

Resident::Resident(id<MTLDevice> device) : state(std::make_shared<State>()) { state->device = device; }
Resident::~Resident() {
    ++state->turn;
    const auto s = state;       // ends that still wait hold the state too, so it must not hold the weights any longer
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
void Resident::use() {
    ++state->turn;
    const auto s = state;
    if (@available(macOS 15, *)) dispatch_async(s->queue, ^{
        if (s->held) return;
        s->held = true;
        for (id<MTLResidencySet> set in s->sets) [set requestResidency];
    });
}
void Resident::rest() {
    const uint64_t mine = ++state->turn;
    const auto s = state;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, int64_t(keep()*1e9)), s->queue, ^{ if (s->turn == mine && s->held) { end_all(s->sets); s->held = false; } });
}
void Resident::wait() { dispatch_sync(state->queue, ^{}); }

}  // namespace core
