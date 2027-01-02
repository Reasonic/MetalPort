// engine_c.h on top of the engine. Muse Glimmer and Qwen4 write answers, each with its draft.
#include "engine_c.h"
#include "muse_draft/writer.h"
#include "qwen4_draft/writer.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <unordered_set>

using namespace core;
static_assert(MP_ROWS == ROWS && MP_CHATS == CHATS && sizeof(Record::tokens) == sizeof(mp_gain::tokens) && MP_ENDS <= sizeof(Wish::end)/4);
static_assert(int(MP_GOES_ON) == ROUND_GOES_ON && int(MP_END) == ROUND_END && int(MP_LIMIT) == ROUND_LIMIT && int(MP_HALT) == ROUND_HALT && int(MP_FAULT) == ROUND_FAULT);

// A piece with a state begins with a page for us, then come its two places (model.h: lend_states), or one in a copy. A place holds all tokens before a check in one sum, and beside them the
// check's rows that were accepted. So a chat can go on behind each of these rows, and only from there.
// `text` is a check value of the chat's tokens up to each of these places: a state that is named with another text is refused, as nothing else would show it
struct Held { int32_t good, before, rows; uint64_t text[ROWS + 1]; };
// busy: submissions under way that write here. last: the newest place. mark: another one whenever something else than the next round of the same chat sets this head. All 0: new memory, and so are its places
struct Head { int32_t used, busy, last; uint64_t mark; Held place[2]; };
static constexpr size_t PAGE = 16384;
static_assert(sizeof(Head) <= PAGE);
static uint64_t mixed(uint64_t h, int32_t token) { h = (h ^ (uint64_t(uint32_t(token)) + 1))*0x9e3779b97f4a7c15ull; return h ^ h >> 29; }
static uint64_t mixed(uint64_t h, const int32_t * tokens, int count) { for (int i = 0; i < count; ++i) h = mixed(h, tokens[i]); return h; }

struct mp_engine {
    std::unique_ptr<Engine> engine;
    std::unique_ptr<Model> model;
    std::unique_ptr<Writer> writer;
    std::string error;
    bool stopped = false;                       // something failed halfway

    std::vector<Shelf> shelves;                 // the target's, then the draft's
    std::unordered_map<uint64_t, id<MTLBuffer>> blocks;         // what mp_take gave, by place

    // A place in a round for a chat of the caller. Its memory is lent anew with each call. The last seat is for prompts, so that reading
    // one doesn't disturb those that write
    struct Seat {
        std::unique_ptr<Chat> chat; uint64_t number = 0; bool over = false;
        // Only with states: where it lies, the place of the last check that counted, and what the head has to say about the next one
        uint64_t state = 0, mark = 0; int at = 0; uint64_t text = 0; int32_t token = 0;
    } seats[CHATS + 1];
    uint64_t marks = 0;
    size_t place = 0;                           // bytes of one of a state's two places. 0: this model has none
    int sitting = 0, each = 0;                  // chats of the last round, and rows for each
    static constexpr size_t CALLS = Rounds::SLOTS + 1;
    id<MTLBuffer> tables;                       // [CALLS][CHATS + 1][shelves][blocks of a chat]: submissions under way keep theirs
    size_t call = 0;

    bool reading = false, last = false;         // a piece is under way, and its first token is wanted
    std::vector<int32_t> guesses;               // behind it
    int rows = 0, left = 0;                     // what its result says about them, and most tokens it may give
    int count = 0;                              // its tokens
    Wish wish;
    double since = 0;                           // the last result
    struct Sent { double at; id<MTLCommandBuffer> copies; };
    std::vector<Sent> sent;                     // what is under way, with the copies that went in front of it (nil: none)
    bool given = false;                         // blocks were given back while something was under way, and its seats may still name them
};

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Each call of the border has a pool of its own, as the caller's thread may have none (the worker is plain C++). Without one, whatever the system puts into the thread's pool stays until the thread ends:
// a look at `contents` is enough for a buffer. Only mp_error and mp_notes have none, they give a text of ours.
// Nothing may throw across the border. `work` sets `stopped` while it can no longer go back
template<class F> static int guarded(mp_engine * e, F work) {
    @autoreleasepool {
        try { need(!e->stopped, "the engine has stopped after an error"); work(); return MP_OK; }
        catch (const std::exception & x) { e->error = x.what(); return MP_FAILED; }
        catch (NSException * x) { e->stopped = true; e->error = x.reason.UTF8String ?: "the system reported an error"; return MP_FAILED; }
    }
}

int mp_look(const char * model, const char * draft, char * error, size_t error_size) {
    fail_throws = true;
    @autoreleasepool {
        try {
            need(model, "no model file");
            const auto kind = File(model).texts["general.architecture"];
            if (kind != "muse-glimmer" && kind != "qwen4exp") fail("The new engine can't do models of the kind \"%s\" yet", kind.c_str());
            if (draft) need(File(draft).texts["general.architecture"] == "dflash", "The draft model is not one for the new engine");
            return MP_OK;
        } catch (const std::exception & x) { if (error && error_size) snprintf(error, error_size, "%s", x.what()); return MP_FAILED; }
    }
}
mp_engine * mp_open(const char * kernels, const char * model, const char * draft, const char * models, int32_t context, char * error, size_t error_size) {
    fail_throws = true;
    @autoreleasepool {
        try {
            need(kernels && model && context > 0, "the engine needs its kernels, a model and a number of tokens");
            auto e = std::make_unique<mp_engine>();
            size_t later = 0;
            if (draft) {                        // before the large file is loaded
                File f(draft);
                need(f.texts["general.architecture"] == "dflash", "The draft model is not one for the new engine");
                for (const auto & [name, p] : f.tensors) later += p.bytes;
            }
            e->engine = std::make_unique<Engine>(std::vector<std::string>{kernels});
            e->engine->later = later;
            if (models) e->engine->models = models;
            e->model = open_model(*e->engine, model, context, false);
            const auto & kind = e->model->file.texts["general.architecture"];
            need(kind == "muse-glimmer" || kind == "qwen4exp", "only Muse Glimmer and Qwen4 can write answers so far");
            if (draft && kind == "qwen4exp") e->writer = std::make_unique<qwen4_draft::Writer>(*e->engine, *e->model, draft);
            else if (draft) e->writer = std::make_unique<muse_draft::Writer>(*e->engine, *e->model, draft);
            else e->writer = std::make_unique<Writer>(*e->engine, *e->model);
            e->writer->walk();
            e->engine->certain();
            e->shelves = e->writer->shelves();
            e->place = e->model->states() ? e->model->place() : 0;
            need(e->shelves.size() <= MP_KINDS, "too many kinds of blocks");
            for (auto & s : e->seats) s.chat = e->writer->chat(false);
            e->tables = e->engine->room(mp_engine::CALLS*(CHATS + 1)*e->shelves.size()*size_t(e->model->room/BLOCK)*8);
            if (!getenv("CORE_PREPARE") || atoi(getenv("CORE_PREPARE"))) e->engine->sure();
            return e.release();
        } catch (const std::exception & x) { if (error && error_size) snprintf(error, error_size, "%s", x.what()); return nullptr; }
        catch (NSException * x) { if (error && error_size) snprintf(error, error_size, "%s", x.reason.UTF8String ?: "the system reported an error"); return nullptr; }
    }
}
void mp_close(mp_engine * e) {
    if (!e) return;
    @autoreleasepool {
        if (e->reading) try { e->model->finish([] { return true; }); } catch (const std::exception &) {}
        delete e;
    }
}
const char * mp_error(const mp_engine * e) { return e->error.c_str(); }
const char * mp_notes(const mp_engine * e) { return e->engine->notes.c_str(); }

void mp_about(const mp_engine * e, mp_info * to) { @autoreleasepool {
    *to = {};
    snprintf(to->architecture, sizeof(to->architecture), "%s", e->model->file.texts.at("general.architecture").c_str());
    to->vocab = e->model->vocabulary();
    to->context = e->model->room;
    to->piece = e->model->largest(e->model->room, 0);
    to->rows = e->writer->rows();
    to->together = CHATS;
    to->ahead = Rounds::AHEAD;
    to->drafts = e->writer->drafts();
    to->block = BLOCK;
    to->kinds = int32_t(e->shelves.size());
    for (size_t k = 0; k < e->shelves.size(); ++k) { to->window[k] = e->shelves[k].window; to->bytes[k] = e->shelves[k].bytes; }
    if (e->place) { to->state = PAGE + 2*e->place; to->saved = PAGE + e->place; }
    to->neural = e->model->neural_helps();
} }

int mp_take(mp_engine * e, uint64_t bytes, mp_piece * to) {
    *to = {};
    return guarded(e, [&] {
        need(bytes > 0, "a block of nothing");
        id<MTLBuffer> b = e->engine->room(bytes);
        e->blocks[b.gpuAddress] = b;
        *to = {b.contents, b.gpuAddress};
    });
}
static Head * head_of(id<MTLBuffer> b) { return (Head *) b.contents; }
static id<MTLBuffer> state_at(const mp_engine * e, uint64_t at, bool copies) {           // nil: that is no state (or, with copies, no copy of one either)
    const auto b = e->blocks.find(at);
    return e->place && b != e->blocks.end() && (b->second.length == PAGE + 2*e->place || (copies && b->second.length == PAGE + e->place)) ? b->second : nil;
}
// A seat names the blocks of its chat until the next one comes, which may be never: seat 7 is only used when eight chats write together. So what was given back leaves these lists, or macOS wouldn't get it. Not
// those of a seat that is under way, as a piece doesn't keep its memory itself (commandBufferWithUnretainedReferences)
static bool under_way(const mp_engine * e, size_t seat) { return e->reading ? seat == CHATS : e->writer->rounds.under_way() && seat < size_t(e->sitting); }
static void let_go(mp_engine * e, const Writer::Gone & gone) { if (!fault("seats")) for (size_t i = 0; i <= CHATS; ++i) if (!under_way(e, i)) e->writer->let_go(*e->seats[i].chat, gone); }
int mp_give(mp_engine * e, const mp_piece * p) {
    return guarded(e, [&] {
        if (id<MTLBuffer> b = state_at(e, p->place, false)) {
            need(!head_of(b)->busy, "this state is still written");
            for (auto & s : e->seats) if (s.state == p->place) { s.state = 0; e->model->lend_states(*s.chat, {}); }         // or its memory would stay until the seat's next chat
        }
        const auto b = e->blocks.find(p->place);
        need(b != e->blocks.end(), "this block is not from mp_take, or was given back before");
        const id<MTLBuffer> gone = b->second;
        e->blocks.erase(b);
        let_go(e, [&](id<MTLResource> r) { return r == gone; });
        e->given = e->given || e->reading || e->writer->rounds.under_way();
    });
}

// The blocks that `rows` rows behind a chat see or write have to be there. Nothing is changed
static void look(const mp_engine * e, const mp_part & p, int stored, int rows) {
    need(p.chat != 0, "a chat's number can't be 0");
    need(stored >= 0 && rows > 0, "number of tokens");
    if (stored + rows > e->model->room) fail("a chat can have %d tokens, and this needs room for %d", e->model->room, stored + rows);
    const int end = (stored + rows - 1)/BLOCK;
    if (p.entries <= end) fail("the tables have %d entries, and this needs %d", p.entries, end + 1);
    for (size_t k = 0; k < e->shelves.size(); ++k) {
        const int window = e->shelves[k].window;
        for (int i = window ? std::max(0, stored - window + 1)/BLOCK : 0; i <= end; ++i) {
            const auto b = e->blocks.find(p.table[k][i]);
            if (b == e->blocks.end()) fail("block %d of kind %zu is missing", i, k);
            if (b->second.length < e->shelves[k].bytes*BLOCK) fail("block %d of kind %zu is too small", i, k);
        }
    }
}
// The seat gets this chat's memory for the submission that comes next
static void lend(mp_engine * e, size_t seat, const mp_part & p) {
    auto & chat = *e->seats[seat].chat;
    const size_t entries = size_t(chat.room/BLOCK), kinds = e->shelves.size();
    for (size_t k = 0; k < kinds; ++k) {
        const Span at = {e->tables, ((e->call*(CHATS + 1) + seat)*kinds + k)*entries*8};
        auto * to = (uint64_t *) ((char *) at.buffer.contents + at.at);
        std::vector<id<MTLResource>> held;
        for (size_t i = 0; i < entries; ++i) {
            to[i] = i < size_t(p.entries) ? p.table[k][i] : 0;
            if (const auto b = e->blocks.find(to[i]); b != e->blocks.end()) held.push_back(b->second); else to[i] = 0;
        }
        e->writer->lend(chat, k, at, held);
    }
}
static void look(const mp_engine * e, const mp_copy * copies, int count) {
    for (int i = 0; i < count; ++i) {
        if (id<MTLBuffer> from = state_at(e, copies[i].from, true), to = state_at(e, copies[i].to, true); from || to) {
            need(from && to && from != to, "a state can only be copied to another state, or to a piece for copies of states");
            need(!e->reading && !e->writer->rounds.under_way(), "a state can only be copied when nothing is under way");
            const Head & h = *head_of(from);
            need(h.used && h.place[h.last].good, "this state holds no tokens yet, so it can't be copied");
            for (int k = 0; k < i; ++k) need(copies[k].to != copies[i].from && copies[k].to != copies[i].to, "two copies of states follow each other in one call");
            continue;
        }
        const auto a = e->blocks.find(copies[i].from), b = e->blocks.find(copies[i].to);
        need(a != e->blocks.end() && b != e->blocks.end() && a->second != b->second && a->second.length == b->second.length, "a copy needs two blocks of one size");
    }
}
// Where the next check of a chat begins in its state. `empty`: its place 0 has to be emptied first
struct Begin { id<MTLBuffer> state = nil; int at = 0, kept = 0; uint64_t text = 0; bool empty = false; };
static const Held * reach(const Head & h, int stored, int & at) {
    for (const int t : {h.last, 1 - h.last}) if (const Held & p = h.place[t]; h.used && p.good && p.before <= stored && stored <= p.before + p.rows) { at = t; return &p; }
    return nullptr;
}
static Head copied(const Head & from) { Head h{}; h.used = 1; h.place[0] = from.place[from.last]; return h; }
static Begin begin_of(const mp_engine * e, const mp_part & p, const mp_copy * copies, int count) {       // after these copies. Nothing is changed
    Begin b;
    if (!e->place) return b;
    need(b.state = state_at(e, p.state, false), "this model needs a state for each chat");
    Head h = *head_of(b.state);
    need(!h.busy, "this state is still written");
    for (int i = 0; i < count; ++i) if (copies[i].to == p.state) h = copied(*head_of(state_at(e, copies[i].from, true)));
    b.empty = !p.stored && h.used;
    if (!p.stored) return b;
    need(p.text, "the engine needs the chat's text");
    const Held * held = reach(h, p.stored, b.at);
    if (!held) { if (h.used) fail("this state is at %d tokens and can't go on from %d", h.place[h.last].before + h.place[h.last].rows, p.stored); fail("this state holds no tokens yet, and the chat has %d", p.stored); }
    b.kept = p.stored - held->before;
    b.text = mixed(0, p.text, p.stored);
    need(b.text == held->text[b.kept], "this state belongs to another text");
    return b;
}
// One after the other, as the caller wrote them. Gives the submission, or nil if there is nothing to do
static id<MTLCommandBuffer> copy(mp_engine * e, const mp_copy * copies, int count, const std::vector<Begin> & begins) {
    const bool empties = std::any_of(begins.begin(), begins.end(), [](const Begin & b) { return b.empty; });
    if (!count && !empties) return nil;
    id<MTLCommandBuffer> cb = [e->engine->queue commandBuffer];
    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
    [enc waitForFence:e->engine->fence];
    std::unordered_set<uint64_t> read, written;     // in this encoder. Nobody tracks our buffers, so what needs an earlier copy to be over comes into the next encoder
    const auto apart = [&] {
        [enc updateFence:e->engine->fence];
        [enc endEncoding];
        enc = [cb blitCommandEncoder];
        [enc waitForFence:e->engine->fence];
        read.clear(); written.clear();
    };
    for (int i = 0; i < count; ++i) {
        if (written.count(copies[i].from) || written.count(copies[i].to) || read.count(copies[i].to)) apart();
        read.insert(copies[i].from); written.insert(copies[i].to);
        id<MTLBuffer> from = e->blocks[copies[i].from], to = e->blocks[copies[i].to];
        if (!state_at(e, copies[i].from, true)) { [enc copyFromBuffer:from sourceOffset:0 toBuffer:to destinationOffset:0 size:from.length]; continue; }
        [enc copyFromBuffer:from sourceOffset:PAGE + size_t(head_of(from)->last)*e->place toBuffer:to destinationOffset:PAGE size:e->place];
        *head_of(to) = copied(*head_of(from));
        head_of(to)->mark = ++e->marks;
    }
    if (empties) {                                  // behind the copies: one of them may take what was there
        if (count) apart();
        for (const auto & b : begins) if (b.empty) [enc fillBuffer:b.state range:NSMakeRange(PAGE, e->place) value:0];
    }
    [enc updateFence:e->engine->fence];
    [enc endEncoding];
    [cb commit];
    return cb;
}
// The seat's chat goes on from there. The other place is written next
static void sit(mp_engine * e, mp_engine::Seat & s, const mp_part & p, const Begin & b) {
    s.chat->stored = p.stored; s.chat->kept = b.kept; s.chat->turn = b.at;
    if (!e->place) return;
    auto & h = *head_of(b.state);
    if (!p.stored) { h = {}; h.used = h.place[0].good = 1; }
    h.last = b.at; h.place[b.at].rows = b.kept; h.place[1 - b.at].good = 0;
    s.mark = h.mark = ++e->marks;
    s.state = p.state; s.at = b.at; s.text = b.text; s.token = p.token;
    e->model->text(*s.chat, 0, p.text, p.stored);
}
static void states_of(mp_engine * e, size_t seat) { if (e->place) e->model->lend_states(*e->seats[seat].chat, {state_at(e, e->seats[seat].state, false), PAGE}); }
// A check of this seat counts: its state is in place `at` now
static void counted(mp_engine * e, mp_engine::Seat & s, int at, const Held & held) { auto & h = *head_of(state_at(e, s.state, false)); s.at = at; h.last = s.at; h.place[s.at] = held; s.text = held.text[held.rows]; }
static void busy(mp_engine * e, const mp_engine::Seat & s, int more) { if (e->place) head_of(state_at(e, s.state, false))->busy += more; }
static Wish wish_of(const mp_engine * e, const mp_choice & c) {
    need(c.ends_count >= 0 && c.ends_count <= MP_ENDS, "too many tokens that end an answer");
    return wish(e->model->vocabulary(), c.temperature, c.top_k, c.top_p, c.min_p, c.seed, {c.ends, c.ends + c.ends_count});
}
static void known(const mp_engine * e, int32_t token) { if (token < 0 || token >= e->model->vocabulary()) fail("there is no token %d", token); }

int32_t mp_cut(const mp_engine * e, int32_t stored, int32_t left, int32_t guesses) { @autoreleasepool { return stored < 0 || guesses < 0 || left <= guesses ? 0 : e->model->cut(stored, left, guesses); } }
int mp_soon(mp_engine * e, const int32_t * tokens, int32_t known_ones, int32_t count) {
    return guarded(e, [&] {
        need(known_ones >= 0 && count >= known_ones && (tokens || !count), "number of tokens");
        std::for_each(tokens + std::max(0, known_ones - 2), tokens + count, [&](int32_t t) { known(e, t); });
        e->model->ahead(tokens, size_t(known_ones), size_t(count - known_ones));
    });
}
int32_t mp_back(const mp_engine * e, uint64_t state, int32_t stored) { @autoreleasepool {
    if (!e->place) return 1;
    id<MTLBuffer> b = state_at(e, state, true);
    int at;
    return b && !e->stopped && !head_of(b)->busy && stored >= 0 && (!stored || reach(*head_of(b), stored, at));
} }
int mp_read(mp_engine * e, const mp_part * p, const int32_t * tokens, int32_t count, int32_t more, int32_t last, int32_t guesses, const mp_copy * copies, int32_t copied) {
    return guarded(e, [&] {
        need(!e->reading && !e->writer->rounds.under_way(), "a prompt can only be read when nothing is under way");
        need(count > 0 && count <= e->model->piece(count, p->stored) && more >= 0, "number of tokens in a piece");
        need(guesses >= 0 && guesses < MP_ROWS && guesses < count && (last || !guesses), "number of guesses behind a prompt");
        need(!guesses || p->left > 0, "an answer needs room for a token");
        look(e, *p, p->stored, count);
        look(e, copies, copied);
        std::for_each(tokens, tokens + count, [&](int32_t t) { known(e, t); });
        const Begin b = begin_of(e, *p, copies, copied);
        const Wish w = last ? wish_of(e, p->choice) : Wish{};
        e->rows = guesses ? 1 : 0; e->left = p->left;
        if (!e->model->can_guess()) { count -= guesses; guesses = 0; }
        if (guesses) e->rows += guesses;
        e->guesses.assign(tokens + count - guesses, tokens + count);
        for (auto & s : e->seats) if (s.number == p->chat) s.number = 0;          // its next round begins anew. The chat may have as many tokens as before, but they can be others
        e->stopped = true;
        id<MTLCommandBuffer> made = copy(e, copies, copied, {b});
        e->call = (e->call + 1)%mp_engine::CALLS;
        lend(e, CHATS, *p);
        auto & chat = *e->seats[CHATS].chat;
        sit(e, e->seats[CHATS], *p, b);
        states_of(e, CHATS);
        busy(e, e->seats[CHATS], 1);
        e->seats[CHATS].text = mixed(b.text, tokens, e->place ? count : 0);
        e->writer->start(chat, tokens, count, more, guesses, last);
        e->reading = true; e->last = last; e->wish = w; e->count = count;
        e->sent = {{now(), made}};
        e->stopped = false;
    });
}

int mp_round(mp_engine * e, const mp_part * parts, int32_t count, const mp_copy * copies, int32_t copied) {
    return guarded(e, [&] {
        auto & w = *e->writer;
        const int ahead = w.rounds.under_way();
        need(!e->reading, "a piece of a prompt is still under way");
        need(count > 0 && count <= CHATS, "number of chats in a round");
        need(ahead < Rounds::AHEAD, "no more rounds can be under way");
        bool on = count == e->sitting;                  // the same chats where they are now
        for (int i = 0; i < count && on; ++i) on = parts[i].chat == e->seats[i].number && parts[i].stored == e->seats[i].chat->stored && (ahead || !e->seats[i].over);
        for (int i = 0; i < count && on && e->place; ++i) {             // and their states as the last round left them
            id<MTLBuffer> b = state_at(e, parts[i].state, false);
            on = b && parts[i].state == e->seats[i].state && head_of(b)->mark == e->seats[i].mark;
            for (int k = 0; k < copied; ++k) on = on && copies[k].to != parts[i].state;
        }
        need(on || !ahead, "rounds of other chats, or from another place in these, are still under way");
        need(!on || std::any_of(e->seats, e->seats + count, [](const mp_engine::Seat & s) { return !s.over; }), "these answers are over, and no round can follow");
        mp_info about;
        mp_about(e, &about);
        const int each = on ? e->each : std::min(about.rows, ROWS/count);
        std::vector<Writer::Start> starts;
        std::vector<Begin> begins;
        look(e, copies, copied);
        for (int i = 0; i < count; ++i) {
            const auto & p = parts[i];
            look(e, p, p.stored, each*(ahead + 1));
            for (int k = 0; k < i; ++k) need(parts[k].chat != p.chat && (!e->place || parts[k].state != p.state), "a chat can't be in a round twice");
            if (on) continue;
            need(p.text || !p.stored || !(w.drafts() || e->model->asks()), "the engine needs the chat's text");
            need(p.left > 0, "an answer needs room for a token");
            known(e, p.token);
            starts.push_back({e->seats[i].chat.get(), wish_of(e, p.choice), p.left, uint32_t(p.token)});
            begins.push_back(begin_of(e, p, copies, copied));
        }
        e->stopped = true;
        id<MTLCommandBuffer> made = copy(e, copies, copied, begins);
        e->call = (e->call + 1)%mp_engine::CALLS;
        for (int i = 0; i < count; ++i) lend(e, size_t(i), parts[i]);
        if (!on) {
            for (int i = 0; i < count; ++i) {
                auto & s = e->seats[i];
                s.number = parts[i].chat; s.over = false;
                sit(e, s, parts[i], begins[size_t(i)]);
                states_of(e, size_t(i));
                if (parts[i].stored) w.text(*s.chat, 0, parts[i].text, parts[i].stored);
            }
            e->sitting = count; e->each = each;
            w.begin(starts, each);
        }
        need(w.send(), "the round could not be sent");
        for (int i = 0; i < count; ++i) busy(e, e->seats[i], 1);
        e->sent.push_back({now(), made});
        e->stopped = false;
    });
}

int mp_wait(mp_engine * e, int32_t (*stop)(void *), void * self, mp_result * to) {
    *to = {};
    return guarded(e, [&] {
        need(e->reading || e->writer->rounds.under_way(), "nothing is under way");
        e->stopped = true;
        if (e->reading) {
            Stop asked;
            if (stop) asked = [&] { return stop(self) != 0; };
            const float * scores = e->model->finish(asked);
            const bool wanted = scores;
            auto & chat = *e->seats[CHATS].chat;
            to->stopped = !wanted;
            to->parts = 1;
            busy(e, e->seats[CHATS], -1);
            if (e->place && wanted) {
                Held held{1, chat.stored, 0, {e->seats[CHATS].text}};
                // One piece moves the state to the other place, two that went through in turns (Model::read_together) bring it back to the first, and only the model knows how many they were
                counted(e, e->seats[CHATS], fault("place") ? 1 - chat.turn : chat.turn, held);
                // A longer piece may go through both places (Model::in_sets)
                if (e->count > ROWS) head_of(state_at(e, e->seats[CHATS].state, false))->place[1 - e->seats[CHATS].at].good = 0;
            }
            if (wanted && e->last) {
                // row by row, as round_accept does it on the chip
                auto & gain = to->part[0];
                const int guesses = int(e->guesses.size());
                const uint32_t place = uint32_t(chat.stored - guesses);
                gain.rows = e->rows;
                int tokens[ROWS], * to_tokens = tokens;         // all rows at once, as most guesses come true
                const Wish * wish = &e->wish;
                const size_t words = size_t(e->model->vocabulary());
                dispatch_apply(size_t(guesses + 1), DISPATCH_APPLY_AUTO, ^(size_t row) { to_tokens[row] = choose(scores + row*words, *wish, place + uint32_t(row)); });
                for (int row = 0; !gain.over; ++row) {
                    const int token = tokens[row];
                    if (token < 0) { gain.over = MP_FAULT; break; }
                    gain.tokens[gain.count++] = token;
                    if (std::find(e->wish.end, e->wish.end + e->wish.ends, uint32_t(token)) != e->wish.end + e->wish.ends) gain.over = MP_END;
                    else if (e->rows && gain.count == e->left) gain.over = MP_LIMIT;
                    if (row == guesses || token != e->guesses[size_t(row)]) break;
                }
                chat.take_back(guesses - std::max(0, gain.count - 1));
            }
            e->reading = false;
        } else {
            int before[CHATS];
            for (int i = 0; i < e->sitting; ++i) before[i] = e->seats[i].chat->stored;
            const Record * r = e->writer->next();
            to->parts = e->sitting;
            for (int i = 0; i < e->sitting; ++i) {
                if (auto & s = e->seats[i]; e->place) {
                    busy(e, s, -1);
                    if (!s.over) {              // otherwise the round changed nothing for it
                        // The check's rows that stay: the token that was the newest, and all new ones but the last
                        Held held{1, before[i], int32_t(r[i].kept), {s.text}};
                        for (int k = 0; k < held.rows; ++k) { held.text[k + 1] = mixed(held.text[k], s.token); s.token = int32_t(r[i].tokens[k]); }
                        counted(e, s, 1 - s.at, held);
                    }
                }
                to->part[i].count = int32_t(r[i].kept); to->part[i].rows = int32_t(r[i].rows); to->part[i].over = int32_t(r[i].done);
                std::copy(r[i].tokens, r[i].tokens + r[i].kept, to->part[i].tokens);
                e->seats[i].over = r[i].done;
            }
        }
        if (id<MTLCommandBuffer> made = e->sent.front().copies) {         // in front of what has just ended, so it is over
            [made waitUntilCompleted];
            if (spoiled(made, "copy")) fail("the chip stopped a copy: %s", reason(made));
        }
        const double at = now();
        to->ms = at - std::max(e->since, e->sent.front().at);
        e->since = at;
        e->sent.erase(e->sent.begin());
        if (e->given && !e->reading && !e->writer->rounds.under_way()) {
            let_go(e, [&](id<MTLResource> r) { const auto b = e->blocks.find(((id<MTLBuffer>) r).gpuAddress); return b == e->blocks.end() || b->second != r; });
            e->given = false;
        }
        e->stopped = false;
    });
}
