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

Writer::Writer(Engine & engine, Model & t, const std::string & path) : target(t), draft(engine, path, t.room, borrow(t), t.most),
    rounds(engine, t.vocabulary(), t.score_place(),
        [this](Encoder & e, const Trip & trip) {
            hold(e);
            std::vector<int> tokens;
            for (const auto * c : chats) tokens.push_back(c->stored + each*(rounds.under_way() + 1));
            target.ride(e, chats, each, tokens, trip.checks, trip.lines);
        },
        [this](Encoder & e, const Trip & trip) {        // the target's keys and values, and the draft's work, have nothing to do with each other
            for (size_t i = 0; i < chats.size(); ++i) { e.chat(int(i)); target.gather(e, *chats[i], trip.records + i*Rounds::RECORD); }
            draft.guess(e, trip, each, memories);
        }) {
    for (int k = 0; k < TAKEN; ++k) (*t.lend().taken)[TAKEN_LAYERS[k]] = draft.taken[k];
}

std::unique_ptr<Chat> Writer::chat() {
    auto c = target.chat();
    c->extra = std::make_unique<Memory>(target.engine, target.room);
    return c;
}

// The draft's blocks are reached through addresses
void Writer::hold(Encoder & e) {
    for (const auto * m : memories) { if (!target.engine.trace) [e.enc useResource:m->blocks usage:MTLResourceUsageRead | MTLResourceUsageWrite]; e.held.push_back(m->blocks); }
}

const float * Writer::read(Chat & chat, const int32_t * tokens, int count) {
    need(!rounds.under_way(), "a prompt can't be read while rounds are under way");
    memories = {static_cast<Memory *>(chat.extra.get())};
    auto * text = (uint32_t *) ((char *) memories[0]->text.contents + sizeof(Copy));
    std::copy(tokens, tokens + count, text + chat.stored);
    const int useful = chat.stored + count - WINDOW + 1;            // nobody will look further back
    target.then = [&](Encoder & e, const core::Places & check) {
        hold(e);
        draft.store(e, check, memories, std::max(0, useful - (check.guests[0].tokens - check.guests[0].rows)));
    };
    const float * scores = target.read(chat, tokens, count);
    target.then = nullptr;
    return scores;
}

void Writer::begin(const std::vector<Start> & list, int rows) {
    chats.clear(); memories.clear();
    each = rows;
    over.assign(list.size(), false);
    std::vector<Rounds::Start> starts;
    for (const auto & s : list) {
        chats.push_back(s.chat); memories.push_back(static_cast<Memory *>(s.chat->extra.get()));
        auto * copy = (Copy *) memories.back()->text.contents;
        *copy = Copy{uint32_t(s.chat->stored + 1), 0, 0, 0, 0, 0, {}};
        ((uint32_t *) (copy + 1))[s.chat->stored] = s.token;
        starts.push_back({s.wish, s.left, s.token, uint32_t(s.chat->stored)});
    }
    for (size_t i = 0; i < list.size(); ++i) draft.luck[i] = same_luck ? Draft::Luck{list[i].wish.cold, {list[i].wish.seed[0], list[i].wish.seed[1]}} : Draft::Luck{};
    rounds.begin(starts, each);
    @autoreleasepool {                                  // the first round gets guesses too
        auto & engine = target.engine;
        id<MTLCommandBuffer> cb = [engine.queue commandBuffer];
        Encoder e;
        e.engine = &engine;
        e.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [e.enc waitForFence:engine.fence];
        hold(e);
        draft.aim(e, rounds.coming().checks, rounds.coming().lines, each, memories);
        [e.enc updateFence:engine.fence];
        [e.enc endEncoding];
        [cb commit];
    }
    send();
}

void Writer::send() {
    while (true) {
        for (size_t i = 0; i < chats.size(); ++i) if (!over[i] && chats[i]->stored + each*(rounds.under_way() + 1) > chats[i]->room) return;
        if (!rounds.send()) return;
    }
}

const Record * Writer::next() {
    const Record * r = rounds.next();
    if (!r) return nullptr;
    for (size_t i = 0; i < chats.size(); ++i) { chats[i]->stored += int(r[i].kept); chats[i]->kept = 0; over[i] = r[i].done; }
    send();
    return r;
}

}  // namespace muse_draft
