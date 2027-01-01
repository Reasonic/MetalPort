#include "rounds.h"
#include <algorithm>

namespace core {

static constexpr size_t WISH = 256, CHAIN = 256, RECORD = Rounds::RECORD;
static_assert(sizeof(Wish) <= WISH && sizeof(Chain) <= CHAIN && sizeof(Record) <= RECORD && sizeof(Check)*(CHATS + 1) <= 1024 && sizeof(Line)*ROWS <= 1024);
static constexpr int STAMPS = 4;            // CORE_PARTS: a start and an end for each of these: the check in front of the processor's answer, behind it, the choice, the rest
template<class T> static T * in(Span s) { return (T *) ((char *) s.buffer.contents + s.at); }

Rounds::Rounds(Engine & e, int words, Span s, Part c, Part a) : chooser(e, words), engine(e), scores(s), check(std::move(c)), after(std::move(a)) {
    id<MTLBuffer> b = e.room(CHATS*(WISH + CHAIN) + SLOTS*(2048 + CHATS*RECORD));
    wishes = {b, 0}; chains = {b, CHATS*WISH};
    for (size_t i = 0; i < SLOTS; ++i) {
        const Span at = Span{b, CHATS*(WISH + CHAIN) + i*(2048 + CHATS*RECORD)};
        checks[i] = at; lines[i] = at + 1024; records[i] = at + 2048;
    }
    gates = {e.room(size_t(SLOTS)*STEPS*28), 0};
    event = [e.chip.device newSharedEvent]; answers = [e.chip.device newSharedEvent]; begun = [e.chip.device newSharedEvent];
    listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("rounds", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0))];
    buffers.resize(SLOTS);
}
Rounds::~Rounds() { finish(); }

void Rounds::begin(const std::vector<Start> & list, int rows) {
    need(!list.empty() && list.size() <= CHATS && rows > 0 && int(list.size())*rows <= ROWS, "too many rows for a check");
    finish();
    chats = int(list.size()); each = rows; began = sent; ++starts;
    const int slot = int(sent%SLOTS);
    for (int i = 0; i < SLOTS; ++i) *in<Check>(checks[i]) = Check{uint(chats*rows), 0, 0, 0, 0, 1, 0, 0};
    for (int i = 0; i < chats; ++i) {
        const Start & s = list[size_t(i)];
        need(s.left > 0, "an answer needs room for a token");
        *in<Wish>(wishes + size_t(i)*WISH) = s.wish;
        *in<Chain>(chains + size_t(i)*CHAIN) = Chain{uint(sent), uint(s.left), 0, s.stored, s.token, {}};
        in<Check>(checks[slot])[i + 1] = Check{1, s.stored, s.stored, s.kept, s.turn, 1, uint(i*rows), 0};
        in<Line>(lines[slot])[i*rows] = Line{s.token, 0, 0, 1};
    }
    chooser.clean();
    going = true;
}

void Rounds::walk(const std::vector<Start> & list, int rows) {
    begin(list, rows);
    Encoder e;
    e.engine = &engine;
    encode(e, {checks[0], lines[0], records[0], checks[1], lines[1]}, [] {});
    going = false;
}
bool Rounds::gated() const { static const bool wanted = !getenv("CORE_GATE") || atoi(getenv("CORE_GATE")); return wanted && !engine.trace; }
void Rounds::encode(Encoder & e, const Trip & pass, const std::function<void()> & open) {
    open();
    e.checks = pass.checks;
    e.counts[0] = chats*each;
    for (int i = 0; i < chats; ++i) e.counts[i + 1] = each;
    e.chat(-1);
    Encoder::Gate gate;
    if (gated()) {
        gate.wanted = gates + size_t(sent%SLOTS)*STEPS*28; gate.real = gate.wanted + STEPS*12; gate.whose = gate.real + STEPS*12; gate.most = STEPS;
        e.step("round: gate", "round_gate", {gate.wanted, gate.real, gate.whose}, {STEPS/32, 1, 1}, {32, 1, 1}, uint32_t(chats));
        e.wait();
        e.gate = &gate;
    }
    check(e, pass);
    e.gate = nullptr;
    e.wait();
    open();
    for (int i = 0; i < chats; ++i) {
        const size_t n = size_t(i);
        e.chat(i);
        chooser.encode(e, *in<Wish>(wishes + n*WISH), each, scores, pass.lines, wishes + n*WISH, chains + n*CHAIN, pass.records + n*RECORD, pass.next_checks + (n + 1)*sizeof(Check), pass.next_lines);
        e.wait();
    }
    open();
    e.chat(-1);
    after(e, pass);
}

bool Rounds::send() {
    if (!going || under_way() >= AHEAD) return false;
    @autoreleasepool {
        const int slot = int(sent%SLOTS), then = int((sent + 1)%SLOTS);
        id<MTLCommandBuffer> cb = [engine.queue commandBuffer];
        Encoder e;
        e.engine = &engine;
        int opened = 0;
        // One encoder for all. With CORE_PARTS each of PARTS has its own, with its time
        const auto open = [&] {
            if (opened && !engine.stamps) return;
            if (opened) { [e.enc updateFence:engine.fence]; [e.enc endEncoding]; }
            MTLComputePassDescriptor * d = [MTLComputePassDescriptor computePassDescriptor];
            d.dispatchType = MTLDispatchTypeConcurrent;
            if (engine.stamps) {
                auto * a = d.sampleBufferAttachments[0];
                a.sampleBuffer = engine.stamps;
                const int part = opened ? opened + 1 : 0;       // 0 and 1: the check in front of the processor's answer and behind it. Without one, 1 stays empty
                a.startOfEncoderSampleIndex = size_t(2*(STAMPS*slot + part)); a.endOfEncoderSampleIndex = a.startOfEncoderSampleIndex + 1;
            }
            e.enc = [cb computeCommandEncoderWithDescriptor:d];
            [e.enc waitForFence:engine.fence];         // our buffers are not tracked, so without it two rounds could run at the same time
            if (!e.held.empty()) [e.enc useResources:e.held.data() count:e.held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            e.open = e.bound = false;
            ++opened;
        };
        const Trip trip{checks[slot], lines[slot], records[slot], checks[then], lines[then]};
        if (answer) {
            const uint64_t number = sent + 1;
            const bool first = sent == began;
            const Span before = first ? Span{} : records[(sent + SLOTS - 1)%SLOTS];
            [first ? begun : event notifyListener:listener atValue:first ? starts : sent block:^(id<MTLSharedEvent>, uint64_t) {
                try { answer(trip, before); } catch (const std::exception & x) { if (wrong.empty()) wrong = x.what(); }
                answers.signaledValue = number;
            }];
            e.pause = [&, number](Encoder & now) {
                if (engine.trace) { while (answers.signaledValue < number) usleep(20); return; }
                [now.enc updateFence:engine.fence];
                [now.enc endEncoding];
                [cb encodeWaitForEvent:answers value:number];
                MTLComputePassDescriptor * d = [MTLComputePassDescriptor computePassDescriptor];
                d.dispatchType = MTLDispatchTypeConcurrent;
                if (engine.stamps) {
                    auto * a = d.sampleBufferAttachments[0];
                    a.sampleBuffer = engine.stamps;
                    a.startOfEncoderSampleIndex = size_t(2*(STAMPS*slot + 1)); a.endOfEncoderSampleIndex = a.startOfEncoderSampleIndex + 1;
                }
                now.enc = [cb computeCommandEncoderWithDescriptor:d];
                [now.enc waitForFence:engine.fence];
                if (!now.held.empty()) [now.enc useResources:now.held.data() count:now.held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                now.open = now.bound = false;
            };
        }
        encode(e, trip, open);
        [e.enc updateFence:engine.fence];
        [e.enc endEncoding];
        [cb encodeSignalEvent:event value:++sent];
        [cb commit];
        engine.ready->touch();
        buffers[size_t(slot)] = cb;
    }
    return true;
}

const Record * Rounds::next() {
    if (read == sent) return nullptr;
    const int slot = int(read%SLOTS);
    id<MTLCommandBuffer> cb = buffers[size_t(slot)];
    dispatch_semaphore_t told = dispatch_semaphore_create(0);
    if (event.signaledValue <= read) {
        static MTLSharedEventListener * listener = [MTLSharedEventListener new];
        [event notifyListener:listener atValue:read + 1 block:^(id<MTLSharedEvent>, uint64_t) { dispatch_semaphore_signal(told); }];
        // an error on the chip never signals, so look at the submission from time to time
        while (dispatch_semaphore_wait(told, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC/2))) if (cb.status >= MTLCommandBufferStatusCompleted) break;
    }
    if (cb.status == MTLCommandBufferStatusError) { answers.signaledValue = sent; fail("the chip stopped a round: %s", cb.error.localizedDescription.UTF8String); }
    if (!wrong.empty()) { const auto text = std::exchange(wrong, {}); fail("the processor's part of a round: %s", text.c_str()); }      // written before this round could go on
    if (engine.stamps) {
        [cb waitUntilCompleted];
        NSData * data = [engine.stamps resolveCounterRange:NSMakeRange(size_t(2*STAMPS*slot), 2*STAMPS)];
        const auto * s = (const MTLCounterResultTimestamp *) data.bytes;
        const auto note = [&](const char * name, uint64_t from, uint64_t to) { auto & t = engine.times[name]; t.first += double(to - from)/1e9; ++t.second; };
        const uint64_t checked = s[answer ? 3 : 1].timestamp;
        note("round: check", s[0].timestamp, checked);
        if (answer) note("round: of it, waiting for the processor", s[1].timestamp, std::max(s[1].timestamp, s[2].timestamp));
        note("round: choice", checked, s[5].timestamp);
        note("round: rest (draft)", s[5].timestamp, s[7].timestamp);
    }
    ++read;
    going = false;
    for (int i = 0; i < chats; ++i) {
        const Record & r = last[i] = *in<Record>(records[slot] + size_t(i)*RECORD);
        need(r.number == uint(read), "a round is missing");
        going |= !r.done;
    }
    return last;
}

void Rounds::halt(int chat) { in<Wish>(wishes + size_t(chat)*WISH)->halt = 1; }

void Rounds::finish() {
    for (; read < sent; ++read) [buffers[read%SLOTS] waitUntilCompleted];
}

}  // namespace core
