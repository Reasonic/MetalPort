#include "writer.h"

namespace core {

Writer::Writer(Engine & engine, Model & model) : target(model), rounds(engine, model.vocabulary(), model.score_place(),
    [this](Encoder & e, const Trip & trip) {
        hold(e);
        std::vector<int> tokens;
        for (const auto * c : chats) tokens.push_back(c->stored + each*(rounds.under_way() + 1));
        target.ride(e, chats, each, tokens, trip.checks, trip.lines);
        for (auto * c : chats) c->turn ^= 1;
    },
    [this](Encoder & e, const Trip & trip) { guess(e, trip); }) {
    if (!model.asks()) return;
    const auto questions = [this](const Trip & trip, Span before) {
        const auto at = [](Span s, size_t bytes) { return (const char *) s.buffer.contents + s.at + bytes; };
        std::vector<Model::Question> list;
        for (size_t i = 0; i < chats.size(); ++i) {
            const auto * check = (const Check *) at(trip.checks, (i + 1)*sizeof(Check));
            const auto * record = before.buffer ? (const Record *) at(before, i*Rounds::RECORD) : nullptr;
            list.push_back({chats[i], check, (const Line *) at(trip.lines, check->row*sizeof(Line)), record ? record->tokens : nullptr, record ? int(record->kept) : 0});
        }
        return list;
    };
    rounds.answer = [this, questions](const Trip & trip, Span before) { target.answer(questions(trip, before)); };
    rounds.early = [this, questions](const Trip & trip, Span before) { target.early(questions(trip, before)); };
}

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

void Writer::start(Chat & chat, const int32_t * tokens, int count, int more, int guesses, bool scores) {
    need(!rounds.under_way(), "a prompt can't be read while rounds are under way");
    target.start(chat, tokens, count, follow(chat, count, more - guesses), guesses, scores);      // the draft's window has to be full without the guesses too
}
const float * Writer::read(Chat & chat, const int32_t * tokens, int count) {
    text(chat, chat.stored, tokens, count);
    const float * scores = nullptr;
    for (int at = 0, n; at < count; at += n) { const int before = chat.stored, some = target.piece(count - at, before); start(chat, tokens + at, some, count - at - some, 0, at + some == count); scores = target.finish(); n = chat.stored - before; }      // 0: see Model::read
    return scores;
}

void Writer::begin(const std::vector<Start> & list, int rows) {
    need(rows == 1 || drafts(), "only a draft fills more than one row");
    need(!rounds.under_way() || std::find(over.begin(), over.end(), false) == over.end(), "rounds that still count have not been read");
    need(!target.states() || list.size() == 1 || rounds.gated(), "without the gate, steps of a finished answer would go on with its states");
    chats.clear();
    each = rows;
    over.assign(list.size(), false);
    turns.clear();
    std::vector<Rounds::Start> starts;
    for (const auto & s : list) { chats.push_back(s.chat); turns.push_back(s.chat->turn); starts.push_back({s.wish, s.left, s.token, uint32_t(s.chat->stored), uint32_t(s.chat->kept), uint32_t(1 - s.chat->turn)}); }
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
    bool on = false;
    for (size_t i = 0; i < chats.size(); ++i) {
        if (!over[i]) { chats[i]->stored += int(r[i].kept); chats[i]->kept = int(r[i].kept); turns[i] ^= 1; }      // a round sent before an answer was over changed nothing for it
        over[i] = r[i].done;
        on |= !over[i];
    }
    // No round is under way, or only one in which no answer goes on: it changes no state
    if (!on || !rounds.under_way()) for (size_t i = 0; i < chats.size(); ++i) chats[i]->turn = turns[i];
    // Model::answer of the next round tells the model these tokens. If there is none, nobody has
    if (!rounds.under_way()) for (size_t i = 0; i < chats.size(); ++i) if (r[i].kept) target.text(*chats[i], chats[i]->stored + 1 - int(r[i].kept), (const int32_t *) r[i].tokens, int(r[i].kept));
    return r;
}

}  // namespace core
