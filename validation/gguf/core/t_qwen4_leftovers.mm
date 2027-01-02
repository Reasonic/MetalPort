// t_qwen4_leftovers CORE_FOLDER TARGET.gguf DRAFT.gguf PROMPTS TOKENS: does an answer of Qwen4 depend on what lay in the chat's memory before? A server gives a chat the blocks and the state of another one.
// DRAFT: - for a file with some of the layers only, where the draft finds nothing to read. Then part 3 is left out.
// PROMPTS: a line "name id id ..." for each, at least four. TOKENS: a text's tokens as numbers, at least 5,900.
// Before every single step all of a chat's memory that the step may not need (qwen4.h, Keep) is filled: with zeros, zeros again behind other work, what chat B left there, and 85.3 everywhere. That is the whole
// place that the step writes, of the other place the rows that were taken back, and the blocks behind the stored tokens. Every bit has to be the same. Not NaN: 0 x NaN would be a false alarm.
// 1. Two steps and one more row behind 0, 6, 203, 1,101 and 2,101 stored tokens: checks of 1 to 16 rows with 0 to all rows taken back, then checks, short prompts and pieces of 17 to 1,024 tokens, as long as the model takes. Half of the
//    checks share their submission with another chat. EVERY=n: each n-th pair of steps (4), another one behind each length. If a bit differs, each kind of memory is filled alone to find it.
// 2. Controls: the same with each kind of memory that a step does need. Every one has to change the scores, or this test would see nothing.
// 3. Whole answers with the draft in rounds, 1, 2 and 4 chats: also the draft's memory is filled, and the tokens and the number kept from every round have to be the same.
// Ends with 1 if anything differs, or a control doesn't.
#include "../../../metalport/gguf/core/qwen4_draft/writer.h"
#include "../../../metalport/gguf/core/qwen4.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>

using namespace core;
using Ids = std::vector<int32_t>;
using Scores = std::vector<float>;
enum Keeps { STATE, WINDOW_ROWS, KEYS_ROWS, VALUES_ROWS, GATES, GRAM_ROWS, STORED_KEYS, STORED_VALUES, INDEX, GROUPS, KINDS };
static const char * const KIND[] = {"state", "window", "keys", "values", "gates", "n-grams", "stored keys", "stored values", "index", "groups"};
enum Filling { ZEROS, AGAIN, OF_B, LARGE, FILLINGS };
static const char * const FILLED[] = {"", "zeros again", "what B left", "85.3"};
struct Area { char * at; size_t bytes; Keeps kind; bool needed; };
struct Step { int rows; bool open; int back; };
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 6) fail("usage: CORE_FOLDER TARGET DRAFT PROMPTS TOKENS");
    const double began = now();
    const int every = getenv("EVERY") ? atoi(getenv("EVERY")) : 4;
    std::vector<Ids> prompts;
    { std::ifstream f(argv[4]); for (std::string line; std::getline(f, line);) { std::istringstream s(line); std::string name; s >> name; prompts.emplace_back(); for (int t; s >> t;) prompts.back().push_back(t); } }
    std::ifstream f(argv[5]);
    const Ids all((std::istream_iterator<int32_t>(f)), std::istream_iterator<int32_t>());
    need(prompts.size() >= 4 && all.size() >= 5900 && every > 0, "four prompts and a text of 5,900 tokens");
    const Ids a(all.begin(), all.begin() + 3200), b(all.begin() + 3200, all.end());
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], 13*BLOCK, false);
    std::unique_ptr<qwen4_draft::Writer> with_draft;
    if (strcmp(argv[3], "-")) { with_draft = std::make_unique<qwen4_draft::Writer>(engine, *model, argv[3]); with_draft->walk(); }
    const size_t words = size_t(model->vocabulary()), block = model->shelves[0].bytes*BLOCK;
    need(model->most > ROWS && block%qwen4::SHARE == 0, "this is the test of Qwen4's blocks, with pieces of a prompt");
    model->list();
    printf("loaded after %.1f s\n", now() - began);
    bool bad = false;

    // All of a chat's memory, always in the same order, and what its next step needs of it
    const auto states_of = [&](const Chat & c) { auto list = c.memory(); list.resize(list.size() - size_t((c.stored + BLOCK - 1)/BLOCK)); return list; };
    const auto blocks_of = [](const Chat & c) { return (char *) ((id<MTLBuffer>) c.held[0]).contents; };
    const auto areas = [&](const Chat & c) {
        std::vector<Area> list;
        const auto rows = [&](char * at, size_t bytes, size_t row, size_t from, size_t to, Keeps kind) {          // rows `from` to `to` - 1 are needed
            from *= row; to *= row;
            need(from <= to && to <= bytes, "rows outside of their memory");
            if (from) list.push_back({at, from, kind, false});
            if (to > from) list.push_back({at + from, to - from, kind, true});
            if (bytes > to) list.push_back({at + to, bytes - to, kind, false});
        };
        const auto pieces = states_of(c);
        const size_t kept = size_t(c.kept), whole = size_t(qwen4::VALUES)*qwen4::HEAD*qwen4::HEAD*4;
        int place = 0;
        for (size_t i = 0; i < pieces.size(); place ^= 1) {
            const bool here = place == c.turn;
            const size_t k = here ? kept : 0;
            const auto next = [&](size_t row, size_t from, size_t to, Keeps kind) { const auto & p = pieces[i++]; rows(p.first, p.second, row, here ? from : 0, here ? to : 0, kind); };
            need(i + 5 <= pieces.size() && pieces[i].second == whole, "the states lie in another order");
            next(whole, 0, 1, STATE);
            next(size_t(qwen4::CHANNELS)*4, k, k + qwen4::WINDOW, WINDOW_ROWS);
            next(size_t(qwen4::KEYS)*qwen4::HEAD*4, 0, k, KEYS_ROWS);
            next(size_t(qwen4::VALUES)*qwen4::HEAD*4, 0, k, VALUES_ROWS);
            const auto & gates = pieces[i++];
            const size_t row = size_t(qwen4::VALUES)*4, half = row*ROWS;
            rows(gates.first, half, row, 0, k, GATES);
            rows(gates.first + half, gates.second - half, row, 0, k, GATES);
            if (i < pieces.size() && pieces[i].second != whole) next(size_t(qwen4::STREAMS)*qwen4::WIDTH*4, k, k + qwen4::GRAMS, GRAM_ROWS);
        }
        char * const at = blocks_of(c);
        const size_t stored = size_t(c.stored), groups = size_t(c.stored - c.kept)/qwen4::FOUR, pair = size_t(qwen4::SHARED)*qwen4::WIDE*2, one = size_t(qwen4::HEAD)*2, in_block = size_t(BLOCK/qwen4::FOUR);
        for (size_t n = 0; n < size_t(c.room/BLOCK); ++n) for (size_t u = 0; u < block/qwen4::SHARE; ++u) {
            char * const share = at + n*block + u*qwen4::SHARE;
            const size_t mine = std::min(size_t(BLOCK), stored - std::min(stored, n*BLOCK)), made = std::min(in_block, groups - std::min(groups, n*in_block));
            rows(share + qwen4::KEYS_AT, BLOCK*pair, pair, 0, mine, STORED_KEYS);
            rows(share + qwen4::VALUES_AT, BLOCK*pair, pair, 0, mine, STORED_VALUES);
            rows(share + qwen4::INDEX_AT, BLOCK*one, one, 0, mine, INDEX);
            rows(share + qwen4::GROUPS_AT, in_block*one, one, 0, made, GROUPS);
        }
        return list;
    };

    // Chat B, what it leaves, and then the other work that runs between the steps
    const auto other = model->chat(), chat = model->chat();
    const auto other_states = [&] { return states_of(*other)[0].first; };
    model->read(*other, b.data(), 2600);
    for (int i = 0; i < 2; ++i) model->check({{other.get(), b.data() + 2600 + 16*i, 16, true}});
    const size_t state_bytes = model->place()*2, block_bytes = size_t(other->room/BLOCK)*block;
    const std::vector<char> left_states(other_states(), other_states() + state_bytes), left_blocks(blocks_of(*other), blocks_of(*other) + block_bytes);
    other->forget();
    model->read(*other, b.data(), 600);
    const int other_turn = other->turn;
    const auto again = [&] { other->stored = 600; other->kept = 0; other->turn = other_turn; model->text(*other, 0, b.data(), 600); };
    int works = 0;
    const auto work = [&] { again(); if (works++%3) model->check({{other.get(), b.data() + 600, 16, true}}); else { model->start(*other, b.data() + 600, 45); need(model->finish(), "no scores"); } };

    // kinds: a bit for each kind that is filled, the others get zeros. broken: this kind is filled where it is needed, too
    const auto fill = [&](const Chat & c, int filling, unsigned kinds, int broken) {
        char * const states = states_of(c)[0].first, * const blocks = blocks_of(c);
        for (const auto & x : areas(c)) {
            if (x.needed && x.kind != broken) continue;
            const int how = x.needed ? LARGE : kinds >> x.kind & 1 ? filling : ZEROS;
            if (how == OF_B) memcpy(x.at, x.kind < STORED_KEYS ? left_states.data() + (x.at - states) : left_blocks.data() + (x.at - blocks), x.bytes);
            else memset(x.at, how == LARGE ? 0x55 : 0, x.bytes);
        }
    };
    struct { std::vector<char> bytes; int stored = 0, turn = 0; } base;
    const auto store = [&](int n) {
        chat->forget();
        if (n) model->read(*chat, a.data(), n);
        base.stored = n; base.turn = chat->turn; base.bytes.clear();
        for (const auto & x : areas(*chat)) if (x.needed) base.bytes.insert(base.bytes.end(), x.at, x.at + x.bytes);
    };
    const auto run = [&](const std::vector<Step> & steps, bool shared, int filling, unsigned kinds = ~0u, int broken = -1, size_t when = 0) {
        chat->stored = base.stored; chat->kept = 0; chat->turn = base.turn;
        model->text(*chat, 0, a.data(), base.stored);
        size_t at = 0;
        for (const auto & x : areas(*chat)) if (x.needed) { memcpy(x.at, base.bytes.data() + at, x.bytes); at += x.bytes; }
        Scores out;
        for (size_t i = 0; i < steps.size(); ++i) {
            const auto & s = steps[i];
            if (filling == AGAIN || filling == OF_B) work();
            fill(*chat, filling, kinds, i == when ? broken : -1);
            Ids ids(a.begin() + chat->stored, a.begin() + chat->stored + s.rows);
            for (int k = 1; k <= s.back; ++k) ids[ids.size() - size_t(k)] = b[size_t(k)];            // those that are taken back are others than the right ones
            if (s.rows <= ROWS) {
                std::vector<Part> parts = {{chat.get(), ids.data(), s.rows, s.open}};
                const int beside = shared && s.rows <= ROWS/2 ? ROWS/2 : 0;
                if (beside) { again(); parts.insert(parts.begin(), {other.get(), b.data() + 600, beside, true}); }
                const float * l = model->check(parts) + size_t(beside)*words;
                const int seen = std::min(s.rows, 8);
                out.insert(out.end(), l + size_t(s.rows - seen)*words, l + size_t(s.rows)*words);
            } else {
                need(!s.open && !s.back, "a piece can't be taken back");
                model->start(*chat, ids.data(), s.rows);
                const float * l = model->finish();
                need(l, "no scores");
                out.insert(out.end(), l, l + words);
            }
            chat->take_back(s.back);
        }
        return out;
    };
    const auto differ = [](const Scores & x, const Scores & y, double * most = nullptr) {
        size_t n = 0;
        for (size_t i = 0; i < x.size(); ++i) if (memcmp(&x[i], &y[i], 4)) { ++n; if (most) *most = std::isfinite(x[i]) ? std::max(*most, std::fabs(double(x[i]) - y[i])) : INFINITY; }
        return n;
    };

    printf("1. steps: the rest of the memory was filled with zeros, against the same with other values there\n");
    const std::vector<Step> firsts = {{0, true, 0}, {1, true, 0}, {16, true, 0}, {16, true, 1}, {16, true, 3}, {8, true, 8}, {3, true, 1}, {16, true, 13}},
        seconds = {{1, true, 0}, {3, true, 0}, {8, true, 2}, {16, true, 0}, {3, false, 0}, {16, false, 0}, {17, false, 0}, {45, false, 0}, {100, false, 0}, {256, false, 0}, {512, false, 0}, {1024, false, 0}};
    int cases = 0, wrong = 0;
    const int lengths[] = {0, 6, 203, 1101, 2101};
    for (size_t n = 0; n < std::size(lengths); ++n) { @autoreleasepool {
        store(lengths[n]);
        int here = 0;
        for (size_t i = 0; i < firsts.size(); ++i) for (size_t k = 0; k < seconds.size(); ++k) {
            if (((i + k + n)%size_t(every) && (n || i)) || seconds[k].rows > model->most) continue;            // a new chat's first step: all of them
            std::vector<Step> steps;
            if (firsts[i].rows) steps.push_back(firsts[i]);
            steps.push_back(seconds[k]);
            steps.push_back({1, true, 0});
            const bool shared = k%2;
            const Scores right = run(steps, shared, ZEROS);
            for (const float x : right) need(std::isfinite(x), "scores that are no numbers");
            ++cases; ++here;
            for (int filling = AGAIN; filling < FILLINGS; ++filling) {
                double most = 0;
                const size_t others = differ(run(steps, shared, filling), right, &most);
                if (!others) continue;
                bad = true;
                if (++wrong > 12) continue;
                printf("  behind %d tokens:", lengths[n]);
                for (const auto & s : steps) printf(" %d rows%s (%d taken back),", s.rows, s.open ? "" : " of a prompt", s.back);
                printf(" %s: DIFFERENT in %zu of %zu scores, by up to %.4f. Alone:", FILLED[filling], others, right.size(), most);
                for (int kind = 0; kind < KINDS; ++kind) if (differ(run(steps, shared, filling, 1u << kind), right)) printf(" %s", KIND[kind]);
                printf("\n");
            }
        }
        printf("  behind %4d tokens: %d pairs of steps, %d different so far, after %.0f s\n", lengths[n], here, wrong, now() - began);
    } }

    printf("2. controls: memory that a step needs is filled with 85.3, so the scores have to change\n");
    const auto control = [&](int n, const std::vector<Step> & steps, size_t when, const std::vector<int> & kinds) {
        store(n);
        const Scores right = run(steps, false, ZEROS);
        printf("  behind %4d tokens:", n);
        for (const int kind : kinds) { const size_t others = differ(run(steps, false, ZEROS, ~0u, kind, when), right); if (!others) bad = true; printf(" %s %s,", KIND[kind], others ? "seen" : "NOT SEEN"); }
        printf("\n");
    };
    control(0, {{16, true, 0}, {1, true, 0}}, 0, {STATE, WINDOW_ROWS, GRAM_ROWS});
    control(203, {{16, true, 5}, {16, true, 0}, {1, true, 0}}, 1, {STATE, WINDOW_ROWS, KEYS_ROWS, VALUES_ROWS, GATES, GRAM_ROWS, STORED_KEYS, STORED_VALUES});
    control(203, {{16, true, 5}, {45, false, 0}, {1, true, 0}}, 1, {STATE, WINDOW_ROWS, KEYS_ROWS, VALUES_ROWS, GATES, GRAM_ROWS, STORED_KEYS, STORED_VALUES});
    control(2101, {{16, true, 5}, {16, true, 0}, {1, true, 0}}, 1, {INDEX, GROUPS});

    const auto finish = [&](const char * also) { printf("%d cases after %.0f s%s. %s\n", cases, now() - began, also, bad ? "NOT GOOD" : "good: nothing depends on what lay in the chat's memory before, and every control was seen"); return int(bad); };
    if (!with_draft) return finish(", without the draft");
    auto & writer = *with_draft;
    printf("3. whole answers with the draft, 64 tokens, after %.0f s\n", now() - began);
    const Wish greedy = wish(int(words), 0, 0, 1, 0, 1, {248044, 248046});
    struct Told { Ids tokens, kept; };
    const auto begin = [&](Chat & c, const Ids & p) { return Writer::Start{&c, greedy, 64, uint32_t(choose(writer.read(c, p.data(), int(p.size())), greedy, uint32_t(p.size())))}; };
    const auto write = [&](const std::vector<Writer::Start> & starts, int each) {
        Told told;
        for (const auto & s : starts) told.tokens.push_back(int32_t(s.token));
        writer.begin(starts, each);
        while (writer.send()) {}
        while (const Record * r = writer.next()) {
            while (writer.send()) {}
            for (size_t i = 0; i < starts.size(); ++i) { told.kept.push_back(int32_t(r[i].kept)); told.tokens.insert(told.tokens.end(), r[i].tokens, r[i].tokens + r[i].kept); }
        }
        while (!told.kept.empty() && !told.kept.back()) told.kept.pop_back();        // rounds behind the end
        return told;
    };
    for (const int together : {1, 2, 4}) { @autoreleasepool {
        const int each = std::min(writer.rows(), ROWS/together);            // as in engine_c.mm
        Told right;
        for (int filling = 0; filling < FILLINGS; ++filling) {
            std::vector<std::unique_ptr<Chat>> chats;
            std::vector<Writer::Start> starts;
            for (int i = 0; i < together; ++i) {
                chats.push_back(writer.chat());
                auto & c = *chats.back();
                auto & draft = static_cast<qwen4_draft::Memory &>(*c.extra);
                if (filling == AGAIN) work();
                if (filling == OF_B) {              // B answers on it. Then it is a new chat as in a server: only what a first step needs is emptied
                    write({begin(c, Ids(b.begin(), b.begin() + 900))}, writer.rows());
                    c.stored = c.kept = c.turn = 0;
                    model->text(c, 0, nullptr, 0);
                    for (const auto & x : areas(c)) if (x.needed) memset(x.at, 0, x.bytes);
                }
                if (filling == LARGE) {
                    fill(c, LARGE, ~0u, -1);
                    for (id<MTLResource> r : draft.held) memset(((id<MTLBuffer>) r).contents, 0x55, ((id<MTLBuffer>) r).length);
                    memset(draft.text.contents, 0x55, draft.text.length);
                    draft.few = true;
                }
            }
            for (int i = 0; i < together; ++i) starts.push_back(begin(*chats[size_t(i)], prompts[size_t(i)]));
            const Told t = write(starts, each);
            if (!filling) { right = t; printf("  %d chats, %d rows each: %zu tokens in %zu rounds", together, each, t.tokens.size(), t.kept.size()/size_t(together)); ++cases; continue; }
            const bool words_same = t.tokens == right.tokens, good = words_same && t.kept == right.kept;
            bad |= !good;
            printf(", %s: %s", FILLED[filling], good ? "same" : words_same ? "OTHER ROUNDS" : "DIFFERENT");
        }
        printf("\n");
    } }
    return finish("");
} }
