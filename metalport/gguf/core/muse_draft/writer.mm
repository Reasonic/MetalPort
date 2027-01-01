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
            hold(e, memories);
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

std::unique_ptr<Chat> Writer::chat(bool own) {
    auto c = target.chat(own);
    c->extra = std::make_unique<Memory>(target.engine, target.room, own);
    return c;
}

// The draft's blocks are reached through addresses
void Writer::hold(Encoder & e, const std::vector<Memory *> & list) {
    for (const auto * m : list) {
        if (!target.engine.trace) [e.enc useResources:m->held.data() count:m->held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        e.held.insert(e.held.end(), m->held.begin(), m->held.end());
    }
}

void Writer::start(Chat & chat, const int32_t * tokens, int count, int more) {
    need(!rounds.under_way(), "a prompt can't be read while rounds are under way");
    const std::vector<Memory *> one = {static_cast<Memory *>(chat.extra.get())};
    const int useless = std::max(0, count + more - WINDOW + 1);     // nobody will look further back
    target.start(chat, tokens, count, {useless, [=, this](Encoder & e, const core::Places & check, const std::map<int, Span> & streams, int first) {
        Span from[TAKEN];
        for (int k = 0; k < TAKEN; ++k) from[k] = streams.at(TAKEN_LAYERS[k]);
        hold(e, one);
        draft.store(e, check, one, useless - first, from);
    }});
}
const float * Writer::read(Chat & chat, const int32_t * tokens, int count) {
    auto * text = (uint32_t *) ((char *) static_cast<Memory *>(chat.extra.get())->text.contents + sizeof(Copy));
    std::copy(tokens, tokens + count, text + chat.stored);
    const float * scores = nullptr;
    for (int at = 0, n; at < count; at += n) { n = target.piece(count - at); start(chat, tokens + at, n, count - at - n); scores = target.finish(); }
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
        hold(e, memories);
        draft.aim(e, rounds.coming().checks, rounds.coming().lines, each, memories);
        [e.enc updateFence:engine.fence];
        [e.enc endEncoding];
        [cb commit];
    }
}

bool Writer::send() {
    for (size_t i = 0; i < chats.size(); ++i) if (!over[i] && chats[i]->stored + each*(rounds.under_way() + 1) > chats[i]->room) return false;
    return rounds.send();
}

const Record * Writer::next() {
    const Record * r = rounds.next();
    if (!r) return nullptr;
    for (size_t i = 0; i < chats.size(); ++i) { chats[i]->stored += int(r[i].kept); chats[i]->kept = 0; over[i] = r[i].done; }
    return r;
}

}  // namespace muse_draft
