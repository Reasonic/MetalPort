#include "writer.h"

namespace core {

Writer::Writer(Engine & engine, Model & model) : target(model), rounds(engine, model.vocabulary(), model.score_place(),
    [this](Encoder & e, const Trip & trip) {
        hold(e);
        std::vector<int> tokens;
        for (const auto * c : chats) tokens.push_back(c->stored + each*(rounds.under_way() + 1));
        target.ride(e, chats, each, tokens, trip.checks, trip.lines);
    },
    [this](Encoder & e, const Trip & trip) { guess(e, trip); }) {}

void Writer::lend(Chat & chat, size_t shelf, Span table, const std::vector<id<MTLResource>> & blocks) {
    need(shelf < target.shelves.size(), "no such kind of blocks");
    if (chat.tables.size() < target.shelves.size()) chat.tables.resize(target.shelves.size());
    if (!shelf) chat.held.clear();
    chat.tables[shelf] = table;
    chat.held.insert(chat.held.end(), blocks.begin(), blocks.end());
}
void Writer::guess(Encoder &, const Trip &) {}

void Writer::walk() {
    target.engine.walk([&] {
        std::vector<std::unique_ptr<Chat>> some;
        for (int i = 0; i < CHATS; ++i) { some.push_back(chat(false)); some.back()->tables.resize(target.shelves.size()); }
        const int words = target.vocabulary();
        for (const Wish & w : {wish(words, 0, 0, 1, 0, 1, {}), wish(words, 0.7, 40, 0.9, 0, 1, {})}) for (int n = 1; n <= CHATS; ++n) {
            each = std::min(rows(), ROWS/n);
            chats.clear();
            std::vector<Start> list;
            std::vector<Rounds::Start> starts;
            for (int i = 0; i < n; ++i) { chats.push_back(some[size_t(i)].get()); list.push_back({chats.back(), w, 1, 0}); starts.push_back({w, 1, 0, 0}); }
            ready(list);
            rounds.walk(starts, each);
        }
        for (int count = 1; count <= ROWS; ++count) if (const Follow f = follow(*some[0], count, 0); f.steps) {
            Encoder e;
            e.engine = &target.engine; e.counts[0] = e.counts[1] = count;
            Places guests;
            guests.guests[0] = {0, count, count, 0, false};
            f.steps(e, guests, *target.lend().taken, 0);
        }
        chats.clear(); each = 0;
        ready({});
    });
}

void Writer::start(Chat & chat, const int32_t * tokens, int count, int more, int guesses) {
    need(!rounds.under_way(), "a prompt can't be read while rounds are under way");
    target.start(chat, tokens, count, follow(chat, count, more - guesses), guesses);      // the draft's window has to be full without the guesses too
}
const float * Writer::read(Chat & chat, const int32_t * tokens, int count) {
    text(chat, chat.stored, tokens, count);
    const float * scores = nullptr;
    for (int at = 0, n; at < count; at += n) { n = target.piece(count - at, chat.stored); start(chat, tokens + at, n, count - at - n); scores = target.finish(); }
    return scores;
}

void Writer::begin(const std::vector<Start> & list, int rows) {
    need(rows == 1 || drafts(), "only a draft fills more than one row");
    chats.clear();
    each = rows;
    over.assign(list.size(), false);
    std::vector<Rounds::Start> starts;
    for (const auto & s : list) { chats.push_back(s.chat); starts.push_back({s.wish, s.left, s.token, uint32_t(s.chat->stored)}); }
    ready(list);
    rounds.begin(starts, each);
    first(list);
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

}  // namespace core
