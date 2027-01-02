#include "writer.h"
#include "copy.h"
#include <algorithm>

namespace muse_draft {
using namespace core;

static Target borrow(Model & m) {
    const auto l = m.lend();
    need(l.start && l.taken, "this model lends nothing to a draft");
    return {static_cast<const muse::Layer &>(*l.start), static_cast<const muse::Layer &>(*l.end), l.table};
}
static Memory & memory(Chat & c) { return static_cast<Memory &>(*c.extra); }

Writer::Writer(Engine & engine, Model & t, const std::string & path) : core::Writer(engine, t), draft(engine, path, t.room, borrow(t), t.most) {
    for (int k = 0; k < TAKEN; ++k) (*t.lend().taken)[TAKEN_LAYERS[k]] = draft.taken[k];
}

std::unique_ptr<Chat> Writer::chat(bool own) {
    auto c = target.chat(own);
    c->extra = std::make_unique<Memory>(target.engine, target.room, own);
    return c;
}
std::vector<Shelf> Writer::shelves() const { auto all = target.shelves; all.push_back(SHELF); return all; }
void Writer::lend(Chat & chat, size_t shelf, Span table, const std::vector<id<MTLResource>> & blocks) {
    if (shelf < target.shelves.size()) return core::Writer::lend(chat, shelf, table, blocks);
    memory(chat).table = table; memory(chat).held = blocks;
}
void Writer::let_go(Chat & chat, const Gone & gone) { core::Writer::let_go(chat, gone); std::erase_if(memory(chat).held, gone); }
void Writer::text(Chat & chat, int at, const int32_t * tokens, int count) {
    target.text(chat, at, tokens, count);
    std::copy(tokens, tokens + count, (uint32_t *) ((char *) memory(chat).text.contents + sizeof(Copy)) + at);
}

// The draft's blocks are reached through addresses
void Writer::hold(Encoder & e, const std::vector<Memory *> & list) {
    for (const auto * m : list) {
        if (!target.engine.trace) [e.enc useResources:m->held.data() count:m->held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        e.held.insert(e.held.end(), m->held.begin(), m->held.end());
    }
}

Follow Writer::follow(Chat & chat, int count, int more) {
    const std::vector<Memory *> one = {&memory(chat)};
    const int useless = std::max(0, count + more - WINDOW + 1);     // nobody will look further back
    const int begin = useless ? chat.stored + useless : 0;
    return {useless, [=, this](Encoder & e, const core::Places & check, const std::map<int, Span> & streams, int first) {
        Span from[TAKEN];
        for (int k = 0; k < TAKEN; ++k) from[k] = streams.at(TAKEN_LAYERS[k]);
        hold(e, one);
        if (begin) draft.front(e, *one[0], begin);
        draft.store(e, check, one, useless - first, from);
    }};
}

void Writer::ready(const std::vector<Start> & list) {
    memories.clear();
    for (size_t i = 0; i < list.size(); ++i) {
        const auto & s = list[i];
        memories.push_back(&memory(*s.chat));
        auto * copy = (Copy *) memories.back()->text.contents;
        *copy = Copy{uint32_t(s.chat->stored + 1), 0, 0, 0, 0, 0, {}};
        ((uint32_t *) (copy + 1))[s.chat->stored] = s.token;
        draft.luck[i] = same_luck ? Draft::Luck{s.wish.cold, {s.wish.seed[0], s.wish.seed[1]}} : Draft::Luck{};
    }
}
void Writer::first(const std::vector<Start> &) { @autoreleasepool {
    auto & engine = target.engine;
    id<MTLCommandBuffer> cb = [engine.queue commandBuffer];
    Encoder e;
    e.engine = &engine;
    e.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [e.enc waitForFence:engine.fence];
    hold(e, memories);
    draft.aim(e, rounds.coming().checks, rounds.coming().lines, each, memories);
    [e.enc updateFence:engine.fence];
    [e.enc endEncoding];
    if (!fault("first")) [cb encodeSignalEvent:rounds.begun value:rounds.starts];
    [cb commit];
    rounds.opening = cb;
} }
void Writer::guess(Encoder & e, const Trip & trip) {        // the target's keys and values, and the draft's work, have nothing to do with each other
    for (size_t i = 0; i < chats.size(); ++i) { e.chat(int(i)); target.gather(e, *chats[i], trip.records + i*Rounds::RECORD); }
    draft.guess(e, trip, each, memories);
}

}  // namespace muse_draft
