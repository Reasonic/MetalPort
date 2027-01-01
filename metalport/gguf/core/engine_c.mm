// engine_c.h on top of the engine. Muse Glimmer with its draft is the only model that writes answers so far.
#include "engine_c.h"
#include "muse_draft/writer.h"
#include <algorithm>
#include <chrono>
#include <cstring>

using namespace core;
static_assert(MP_ROWS == ROWS && MP_CHATS == CHATS && sizeof(Record::tokens) == sizeof(mp_gain::tokens) && MP_ENDS <= sizeof(Wish::end)/4);
static_assert(int(MP_GOES_ON) == ROUND_GOES_ON && int(MP_END) == ROUND_END && int(MP_LIMIT) == ROUND_LIMIT && int(MP_HALT) == ROUND_HALT && int(MP_FAULT) == ROUND_FAULT);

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
    struct Seat { std::unique_ptr<Chat> chat; uint64_t number = 0; bool over = false; } seats[CHATS + 1];
    int sitting = 0, each = 0;                  // chats of the last round, and rows for each
    static constexpr size_t CALLS = Rounds::SLOTS + 1;
    id<MTLBuffer> tables;                       // [CALLS][CHATS + 1][shelves][blocks of a chat]: submissions under way keep theirs
    size_t call = 0;

    bool reading = false, last = false;         // a piece is under way, and its first token is wanted
    std::vector<int32_t> guesses;               // behind it
    int rows = 0, left = 0;                     // what its result says about them, and most tokens it may give
    Wish wish;
    double since = 0;                           // the last result
    std::vector<double> sent;                   // rounds under way
};

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Nothing may throw across the border. `work` sets `stopped` while it can no longer go back
template<class F> static int guarded(mp_engine * e, F work) {
    @autoreleasepool {
        try { need(!e->stopped, "the engine has stopped after an error"); work(); return MP_OK; }
        catch (const std::exception & x) { e->error = x.what(); return MP_FAILED; }
    }
}

mp_engine * mp_open(const char * kernels, const char * model, const char * draft, const char * models, int32_t context, char * error, size_t error_size) {
    fail_throws = true;
    @autoreleasepool {
        try {
            need(kernels && model && context > 0, "the engine needs its kernels, a model and a number of tokens");
            auto e = std::make_unique<mp_engine>();
            e->engine = std::make_unique<Engine>(std::vector<std::string>{kernels});
            if (models) e->engine->models = models;
            e->model = open_model(*e->engine, model, context, false);
            need(e->model->file.texts["general.architecture"] == "muse-glimmer", "only Muse Glimmer can write answers so far");
            if (draft) e->writer = std::make_unique<muse_draft::Writer>(*e->engine, *e->model, draft);
            else e->writer = std::make_unique<Writer>(*e->engine, *e->model);
            e->writer->walk();
            e->shelves = e->writer->shelves();
            need(e->shelves.size() <= MP_KINDS, "too many kinds of blocks");
            for (auto & s : e->seats) s.chat = e->writer->chat(false);
            e->tables = e->engine->room(mp_engine::CALLS*(CHATS + 1)*e->shelves.size()*size_t(e->model->room/BLOCK)*8);
            return e.release();
        } catch (const std::exception & x) { if (error && error_size) snprintf(error, error_size, "%s", x.what()); return nullptr; }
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

void mp_about(const mp_engine * e, mp_info * to) {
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
}

int mp_take(mp_engine * e, uint64_t bytes, mp_piece * to) {
    *to = {};
    return guarded(e, [&] {
        need(bytes > 0, "a block of nothing");
        id<MTLBuffer> b = e->engine->room(bytes);
        e->blocks[b.gpuAddress] = b;
        *to = {b.contents, b.gpuAddress};
    });
}
int mp_give(mp_engine * e, const mp_piece * p) { return guarded(e, [&] { need(e->blocks.erase(p->place) == 1, "this block is not from mp_take, or was given back before"); }); }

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
        const auto a = e->blocks.find(copies[i].from), b = e->blocks.find(copies[i].to);
        need(a != e->blocks.end() && b != e->blocks.end() && a->second != b->second && a->second.length == b->second.length, "a copy needs two blocks of one size");
    }
}
static void copy(mp_engine * e, const mp_copy * copies, int count) {
    if (!count) return;
    id<MTLCommandBuffer> cb = [e->engine->queue commandBuffer];
    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
    [enc waitForFence:e->engine->fence];
    for (int i = 0; i < count; ++i) { id<MTLBuffer> from = e->blocks[copies[i].from], to = e->blocks[copies[i].to]; [enc copyFromBuffer:from sourceOffset:0 toBuffer:to destinationOffset:0 size:from.length]; }
    [enc updateFence:e->engine->fence];
    [enc endEncoding];
    [cb commit];
}
static Wish wish_of(const mp_engine * e, const mp_choice & c) {
    need(c.ends_count >= 0 && c.ends_count <= MP_ENDS, "too many tokens that end an answer");
    return wish(e->model->vocabulary(), c.temperature, c.top_k, c.top_p, c.min_p, c.seed, {c.ends, c.ends + c.ends_count});
}
static void known(const mp_engine * e, int32_t token) { if (token < 0 || token >= e->model->vocabulary()) fail("there is no token %d", token); }

int32_t mp_cut(const mp_engine * e, int32_t stored, int32_t left, int32_t guesses) { return stored < 0 || guesses < 0 || left <= guesses ? 0 : e->model->cut(stored, left, guesses); }
int mp_read(mp_engine * e, const mp_part * p, const int32_t * tokens, int32_t count, int32_t more, int32_t last, int32_t guesses, const mp_copy * copies, int32_t copied) {
    return guarded(e, [&] {
        need(!e->reading && !e->writer->rounds.under_way(), "a prompt can only be read when nothing is under way");
        need(count > 0 && count <= e->model->piece(count, p->stored) && more >= 0, "number of tokens in a piece");
        need(guesses >= 0 && guesses < MP_ROWS && guesses < count && (last || !guesses), "number of guesses behind a prompt");
        need(!guesses || p->left > 0, "an answer needs room for a token");
        look(e, *p, p->stored, count);
        look(e, copies, copied);
        std::for_each(tokens, tokens + count, [&](int32_t t) { known(e, t); });
        const Wish w = last ? wish_of(e, p->choice) : Wish{};
        e->rows = guesses ? 1 : 0; e->left = p->left;
        if (!e->model->can_guess()) { count -= guesses; guesses = 0; }
        if (guesses) e->rows += guesses;
        e->guesses.assign(tokens + count - guesses, tokens + count);
        e->stopped = true;
        copy(e, copies, copied);
        e->call = (e->call + 1)%mp_engine::CALLS;
        lend(e, CHATS, *p);
        auto & chat = *e->seats[CHATS].chat;
        chat.stored = p->stored; chat.kept = chat.turn = 0;
        e->writer->start(chat, tokens, count, more, guesses);
        e->reading = true; e->last = last; e->wish = w;
        e->sent = {now()};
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
        need(on || !ahead, "rounds of other chats, or from another place in these, are still under way");
        mp_info about;
        mp_about(e, &about);
        const int each = on ? e->each : std::min(about.rows, ROWS/count);
        std::vector<Writer::Start> starts;
        for (int i = 0; i < count; ++i) {
            const auto & p = parts[i];
            look(e, p, p.stored, each*(ahead + 1));
            for (int k = 0; k < i; ++k) need(parts[k].chat != p.chat, "a chat can't be in a round twice");
            if (on) continue;
            need(p.text || !p.stored || !(w.drafts() || e->model->asks()), "the engine needs the chat's text");
            need(p.left > 0, "an answer needs room for a token");
            known(e, p.token);
            starts.push_back({e->seats[i].chat.get(), wish_of(e, p.choice), p.left, uint32_t(p.token)});
        }
        look(e, copies, copied);
        e->stopped = true;
        copy(e, copies, copied);
        e->call = (e->call + 1)%mp_engine::CALLS;
        for (int i = 0; i < count; ++i) lend(e, size_t(i), parts[i]);
        if (!on) {
            for (int i = 0; i < count; ++i) {
                auto & s = e->seats[i];
                s.number = parts[i].chat; s.over = false;
                s.chat->stored = parts[i].stored; s.chat->kept = s.chat->turn = 0;
                if (parts[i].stored) w.text(*s.chat, 0, parts[i].text, parts[i].stored);
            }
            e->sitting = count; e->each = each;
            w.begin(starts, each);
        }
        need(w.send(), "the round could not be sent");
        e->sent.push_back(now());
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
            const Record * r = e->writer->next();
            to->parts = e->sitting;
            for (int i = 0; i < e->sitting; ++i) {
                to->part[i].count = int32_t(r[i].kept); to->part[i].rows = int32_t(r[i].rows); to->part[i].over = int32_t(r[i].done);
                std::copy(r[i].tokens, r[i].tokens + r[i].kept, to->part[i].tokens);
                e->seats[i].over = r[i].done;
            }
        }
        const double at = now();
        to->ms = at - std::max(e->since, e->sent.front());
        e->since = at;
        e->sent.erase(e->sent.begin());
        e->stopped = false;
    });
}
