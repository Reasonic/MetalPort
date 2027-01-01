#include "rounds.h"

namespace core {

static constexpr size_t WISH = 256, CHAIN = 256, RECORD = Rounds::RECORD;
static_assert(sizeof(Wish) <= WISH && sizeof(Chain) <= CHAIN && sizeof(Record) <= RECORD && sizeof(Check)*(CHATS + 1) <= 1024 && sizeof(Line)*ROWS <= 1024);
template<class T> static T * in(Span s) { return (T *) ((char *) s.buffer.contents + s.at); }

Rounds::Rounds(Engine & e, int words, Span s, Part c, Part a) : chooser(e, words), engine(e), scores(s), check(std::move(c)), after(std::move(a)) {
    id<MTLBuffer> b = e.room(CHATS*(WISH + CHAIN) + SLOTS*(2048 + CHATS*RECORD));
    wishes = {b, 0}; chains = {b, CHATS*WISH};
    for (size_t i = 0; i < SLOTS; ++i) {
        const Span at = Span{b, CHATS*(WISH + CHAIN) + i*(2048 + CHATS*RECORD)};
        checks[i] = at; lines[i] = at + 1024; records[i] = at + 2048;
    }
    event = [e.chip.device newSharedEvent];
    fence = [e.chip.device newFence];
    buffers.resize(SLOTS);
}
Rounds::~Rounds() { finish(); }

void Rounds::begin(const std::vector<Start> & list, int rows) {
    need(!list.empty() && list.size() <= CHATS && rows > 0 && int(list.size())*rows <= ROWS, "too many rows for a check");
    finish();
    chats = int(list.size()); each = rows;
    const int slot = int(sent%SLOTS);
    for (int i = 0; i < SLOTS; ++i) *in<Check>(checks[i]) = Check{uint(chats*rows), 0, 0, 0, 0, 1, 0, 0};
    for (int i = 0; i < chats; ++i) {
        const Start & s = list[size_t(i)];
        need(s.left > 0, "an answer needs room for a token");
        *in<Wish>(wishes + size_t(i)*WISH) = s.wish;
        *in<Chain>(chains + size_t(i)*CHAIN) = Chain{uint(sent), uint(s.left), 0, s.stored, s.token, {}};
        in<Check>(checks[slot])[i + 1] = Check{1, s.stored, s.stored, 0, 0, 1, uint(i*rows), 0};
        in<Line>(lines[slot])[i*rows] = Line{s.token, 0, 0, 1};
    }
    chooser.clean();
    going = true;
}

bool Rounds::send() {
    if (!going || under_way() >= AHEAD) return false;
    @autoreleasepool {
        const int slot = int(sent%SLOTS), then = int((sent + 1)%SLOTS);
        id<MTLCommandBuffer> cb = [engine.queue commandBuffer];
        Encoder e;
        e.engine = &engine;
        e.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [e.enc waitForFence:fence];             // our buffers are not tracked, so without it two rounds could run at the same time
        e.checks = checks[slot];
        e.counts[0] = chats*each;
        for (int i = 0; i < chats; ++i) e.counts[i + 1] = each;
        const Trip pass{checks[slot], lines[slot], records[slot], checks[then], lines[then]};
        e.chat(-1);
        check(e, pass);
        e.wait();
        for (int i = 0; i < chats; ++i) {
            const size_t n = size_t(i);
            e.chat(i);
            chooser.encode(e, *in<Wish>(wishes + n*WISH), each, scores, pass.lines, wishes + n*WISH, chains + n*CHAIN, pass.records + n*RECORD, pass.next_checks + (n + 1)*sizeof(Check), pass.next_lines);
            e.wait();
        }
        e.chat(-1);
        after(e, pass);
        [e.enc updateFence:fence];
        [e.enc endEncoding];
        [cb encodeSignalEvent:event value:++sent];
        [cb commit];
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
    if (cb.status == MTLCommandBufferStatusError) fail("the chip stopped a round: %s", cb.error.localizedDescription.UTF8String);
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
