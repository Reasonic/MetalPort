#include "draft.h"
#include <algorithm>
#include <cstddef>
#include <cstring>

namespace qwen4_draft {
using namespace core;

static_assert(sizeof(Learnt) <= Memory::COPY);
Memory::Memory(Engine & engine, int room, bool own) {
    text = engine.room(COPY + sizeof(Copy) + (size_t(room) + 2*ROWS)*4);
    if (!own) return;
    core::Chat c(room);
    c.own(engine, {SHELF});
    table = c.tables[0]; held = c.held;
}

Draft::Draft(Engine & engine, const std::string & path, int room, Target t, int rows) : Model(engine, path, room, false), target(t) {
    expect("dflash.", {{"block_count", LAYERS}, {"block_size", PLACES}, {"embedding_length", WIDTH}, {"feed_forward_length", INNER}, {"attention.head_count", HEADS}, {"attention.head_count_kv", SHARED}, {"attention.key_length", HEAD},
        {"attention.value_length", HEAD}, {"attention.sliding_window", WINDOW}, {"attention.layer_norm_rms_epsilon", EPS}, {"attention.causal", 1}, {"rope.freq_base", ROPE}, {"conv_group_size", GROUP}, {"conv_kernel_size", 2},
        {"selector_rank", RANK}, {"selector_top_k", BEST}});
    expect("dflash.", "target_layers", std::vector<double>(TAKEN_LAYERS, TAKEN_LAYERS + TAKEN));
    expect("dflash.", "attention.sliding_window_pattern", std::vector<double>(LAYERS, 1));
    no_more({""}, LAYERS);
    need(file.numbers["tokenizer.ggml.mask_token_id"] == MASK, "the draft has another mask token");
    need(t.start["token_embd"].order == "file", "the draft reads the embedding in the order of the file");
    std::vector<core::Layer *> all;
    for (auto & l : layers) all.push_back(&l);
    fill(all, end, "");
    agree({&end}, {{"selector_hidden", {WIDTH, RANK}, "BF16"}, {"selector_predecessor", {RANK, TOKENS}, "BF16"}, {"selector_successor", {RANK, TOKENS}, "BF16"}, {"fc", {TAKEN*WIDTH, WIDTH}, "Q8_0"},
        {"enc.output_norm", {WIDTH}, "F32"}, {"output_norm", {WIDTH}, "F32"}});
    agree(all, {{"attn_conv_base", {WIDTH, 2, 2}, "F32"}, {"attn_conv_proj", {WIDTH, 4*GROUPS}, "BF16"}, {"ffn_conv_base", {WIDTH, 2, 2}, "F32"}, {"ffn_conv_proj", {WIDTH, 4*GROUPS}, "BF16"},
        {"attn_norm", {WIDTH}, "F32"}, {"ffn_norm", {WIDTH}, "F32"}, {"attn_q_norm", {HEAD}, "F32"}, {"attn_k_norm", {HEAD}, "F32"}, {"attn_q", {WIDTH, HEADS*HEAD}, "Q8_0"}, {"attn_k", {WIDTH, SHARED*HEAD}, "Q8_0"},
        {"attn_v", {WIDTH, SHARED*HEAD}, "Q8_0"}, {"attn_output", {HEADS*HEAD, WIDTH}, "Q8_0"}, {"ffn_gate", {WIDTH, INNER}, "Q8_0"}, {"ffn_up", {WIDTH, INNER}, "Q8_0"}, {"ffn_down", {INNER, WIDTH}, "Q8_0"}});
    engine.later = 0;
    engine.enough(filled);
    for (int i = 0; i < LAYERS; ++i) {
        auto & l = layers[i];
        keys[i] = choose("qdraft.keys", l);
        join[2*i] = choose("qdraft.join", l);
        attention[i] = choose("qdraft.attention", l);
        join[2*i + 1] = choose("qdraft.join", l);
        feed[i] = choose("qdraft.feed", l);
        load(l);
    }
    fuse = choose("qdraft.fuse", end);
    take = choose("qdraft.take", end);
    prompt = choose("qdraft.prompt", end, "qdraft.take");
    for (const auto & l : layers) for (const char * w : {"attn_k", "attn_v"}) if (l[w].type != "Q8_0" || l[w].order != "file") prompt = take;
    start = choose("qdraft.start", end);
    join[2*LAYERS] = choose("qdraft.join", end);
    words = choose("qdraft.words", end);
    pairs = choose("qdraft.pairs", end);
    load(end);
    constexpr size_t ROW = size_t(WIDTH)*4;
    auto & p = places;
    // input holds the sum of a whole check too, so ROWS
    std::vector<std::pair<Span *, size_t>> list = {{&p.stream, PLACES*ROW}, {&p.sum2, PLACES*ROW}, {&p.owed, PLACES*ROW}, {&p.input, ROWS*ROW}, {&p.input16, ROWS*ROW/2}, {&p.scores, size_t(ROWS)*TOKENS*4}, {&p.scratch, Places::SCRATCH},
        {&p.sum, ROWS*ROW}, {&p.fresh, size_t(LAYERS)*2*SHARED*ROWS*HEAD*2}, {&p.mix, size_t(2)*PLACES*4*GROUPS*4}, {&p.ids, PLACES*BEST*4}, {&p.unary, PLACES*BEST*4}, {&p.pairs, PLACES*BEST*BEST*4}};
    for (auto & s : taken) list.push_back({&s, size_t(rows)*ROW});
    plan(list);
    for (int k = 0; k < TAKEN; ++k) p.taken[k] = taken[k];
    gates = engine.room(size_t(TURNS)*CHATS*2*STEPS*12);
    // ms of a round with 1 to 8 rows that count, draft included. The check is always encoded for 8. M4 Max: middle times of real rounds (core-draft-q4-write, 1 January 2027, 639 rounds. 1 row: only two
    // of them, so the line through the others). M5: all calculated (.cache/team/own-engine-qwen4.md)
    static constexpr float M4[] = {0, 15.3f, 16.0f, 17.0f, 17.5f, 18.2f, 18.9f, 19.6f, 20.2f}, M5[] = {0, 28.0f, 30.2f, 32.2f, 34.1f, 35.9f, 37.6f, 39.3f, 41.0f};
    std::copy(std::begin(M4), std::end(M4), rule.ms);
    if (engine.chip.unit) std::copy(std::begin(M5), std::end(M5), rule.ms);
}

void Draft::part(Encoder & e, const Choice * c, int rows, const core::Layer & l, const Places & p) {
    const Way * w = c->at[rows];
    if (!w) fail("no way for %s with %d rows", c->part, rows);
    e.round = w->round;
    w->encode(e, l, p, rows);
    e.round = 1;
    e.wait();
}

void Draft::fresh(Encoder & e, int rows, const Places & given) {
    Places p = given;
    p.input16.buffer = keys[0]->at[rows] && keys[0]->at[rows]->input16 ? given.input16.buffer : nil;
    e.chat(-1);
    part(e, fuse, rows, end, p);
    for (int half = 0; half < 2; ++half) {          // the products of all layers run beside each other, then what follows
        p.second = half;
        for (int i = 0; i < LAYERS; ++i) {
            const Way * w = keys[i]->at[rows];
            if (!w) fail("no way for qdraft.keys with %d rows", rows);
            e.round = w->round;
            w->encode(e, layers[i], p, rows);
            e.round = 1;
        }
        e.wait();
    }
}

void Draft::store(Encoder & e, const core::Places & check, const std::vector<Memory *> & chats, int skip, const Span * given) {
    const std::vector<int> counts(e.counts, e.counts + CHATS + 1);
    const bool once = whole && target.scratch.buffer && !strcmp(prompt->part, "qdraft.prompt");
    const int most = once ? WIDEST : ROWS;
    for (int i = 0; i < check.chats; ++i) for (int from = skip; from < check.guests[i].rows; from += most) {
        const int n = std::min(most, check.guests[i].rows - from);
        const size_t row = size_t(check.guests[i].row + from);
        const Span all = e.checks;
        Places p = places;
        p.chats = 1;
        p.guests[0].rows = n;
        p.lines = check.lines + row*sizeof(Line);
        p.table[0] = chats[size_t(i)]->table;
        for (int k = 0; k < TAKEN; ++k) p.taken[k] = (given ? given[k] : taken[k]) + row*WIDTH*4;
        p.text = true;
        p.from = from;
        e.checks = all + size_t(i)*sizeof(Check);
        e.counts[0] = e.counts[1] = n;
        if (once) { e.chat(-1); p.wide = target.scratch; p.layers = layers; part(e, prompt, n, end, p); }       // chat: a new encoder knows no rows yet, and `walk` would prepare kernels for 0 of them
        else { fresh(e, n, p); part(e, take, n, end, p); }
        e.checks = all;
    }
    std::copy(counts.begin(), counts.end(), e.counts);
    e.chat(-1);
}

void Draft::guess(Encoder & e, const Trip & trip, int each, const std::vector<Memory *> & chats) {
    Places p = places;
    p.lines = trip.lines;
    p.chats = int(chats.size());
    e.checks = trip.next_checks;
    for (int i = 0; i < p.chats; ++i) {         // beside the first steps of `fresh`
        const auto & m = *chats[size_t(i)];
        p.guests[i].row = i*each; p.guests[i].rows = each;
        p.table[i] = m.table;
        struct { uint32_t rows, control; } use = {uint32_t(each), CONTROL};
        e.chat(i);
        e.step("qdraft.learn", "qdraft_learn", {{m.text, 0}}, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1), rule);
        if (copies) e.step("qdraft.copy", "draft_copy", {e.check, trip.records + size_t(i)*Rounds::RECORD + offsetof(Record, tokens), trip.next_lines + size_t(i*each)*sizeof(Line), {m.text, Memory::COPY}, {m.text, Memory::COPY + sizeof(Copy)}},
            MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1), use);
    }
    e.checks = trip.checks;
    fresh(e, p.chats*each, p);
    e.checks = trip.next_checks;
    e.chat(-1);
    part(e, take, p.chats*each, end, p);
    aim(e, trip.next_checks, trip.next_lines, each, chats);
}

void Draft::look(Memory & m, int stored) const {
    const uint32_t * t = m.tokens();
    int rare = 0, seen = 0;
    for (int i = stored; i >= 0 && seen < RECENT; --i) if (t[i] < uint32_t(CONTROL)) { ++seen; rare += t[i] >= uint32_t(FIRST); }      // marks of the chat format are no words
    m.few = words_used == FEW || (words_used == BY_TEXT && rare <= (m.few ? HIGH : LOW));
}

// Keys, then values, of each head. Attention takes 32 tokens at once
static_assert(SHARE == size_t(BLOCK)*2*SHARED*HEAD*2);
static Blank zeros(BlankWhat what, int from = 0) { return {uint32_t(BLOCK), HEAD*2, uint32_t(SHARE), 32, uint32_t(what), uint32_t(from)}; }
void Draft::front(Encoder & e, const Memory & memory, int from) {
    e.chat(0);
    blank(e, memory.table, LAYERS, 2*SHARED, zeros(BLANK_FRONT, from));
    e.chat(-1);
}

void Draft::aim(Encoder & e, Span checks, Span lines, int each, const std::vector<Memory *> & chats) {
    need(each <= PLACES, "this draft guesses at most 7 tokens");
    Places p = places;
    const std::vector<int> counts(e.counts, e.counts + CHATS + 1);
    e.checks = checks;
    for (int i = 0; i < int(chats.size()); ++i) {
        p.chat = i;
        p.words = chats[size_t(i)]->few ? FIRST : TOKENS;
        p.table[i] = chats[size_t(i)]->table;
        p.next = lines + size_t(i)*size_t(each)*sizeof(Line);
        e.counts[i + 1] = PLACES;
        e.chat(i);
        blank(e, p.table[i], LAYERS, 2*SHARED, zeros(BLANK_STORED));
        if (!skip) e.wait();
        Encoder::Gate gate;
        if (skip && !engine.trace) {
            gate.wanted = {gates, size_t((turn*CHATS + i)*2)*STEPS*12}; gate.real = gate.wanted + STEPS*12; gate.most = STEPS;
            e.step("qdraft.gate", "draft_gate", {gate.wanted, gate.real}, 1, STEPS);
            e.wait();
            e.gate = &gate;
        }
        pass(e, PLACES, p);
        if (luck[i].cold) { e.step("qdraft.luck", "draft_luck", {p.ids, p.pairs}, MTLSizeMake(PLACES, 1, 1), MTLSizeMake(32, 1, 1), luck[i]); e.wait(); }
        ChainRule mine = rule;
        mine.rows = uint32_t(each);
        e.step("qdraft.chain", "qdraft_chain", {p.ids, p.pairs, p.next, e.check, {chats[size_t(i)]->text, 0}}, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1), mine);
        e.wait();
        e.gate = nullptr;
    }
    turn = (turn + 1)%TURNS;
    std::copy(counts.begin(), counts.end(), e.counts);
    e.chat(-1);
}

void Draft::pass(Encoder & e, int count, const Places & given) {
    Places p = given;
    const auto show = [&](const char * name, int layer, Span values) { if (seen) seen(name, layer, values); };
    p.join = Places::FIRST;
    const auto before = [&](const Choice * joined, const Choice * next, const Layer & l, const char * norm, bool feeds) {
        p.feed = feeds;
        p.norm = l[norm].data;
        p.input16.buffer = next->at[count] && next->at[count]->input16 ? given.input16.buffer : nil;
        part(e, joined, count, l, p);
        std::swap(p.stream, p.sum2);
        p.turn = 1 - p.turn;
        p.join = Places::MIDDLE;
        p.before = &l;
    };
    part(e, start, count, target.start, p);
    show("embedding", -1, p.stream);
    for (int i = 0; i < LAYERS; ++i) {
        const auto & l = layers[i];
        before(join[2*i], attention[i], l, "attn_norm", false);
        show("stream", i, p.stream);
        part(e, attention[i], count, l, p);
        before(join[2*i + 1], feed[i], l, "ffn_norm", true);
        part(e, feed[i], count, l, p);
    }
    p.feed = false;
    p.join = Places::LAST;
    p.norm = end["output_norm"].data;
    p.table_way = target.table->at[count];
    p.table_layer = &target.end;
    need(p.table_way, "the target's table has no way for the draft's places");
    p.input16.buffer = p.table_way->input16 || words->at[count]->input16 ? given.input16.buffer : nil;
    part(e, join[2*LAYERS], count, end, p);
    show("result_norm", -1, p.input);
    part(e, words, count, end, p);
    part(e, pairs, count, end, p);
}

}  // namespace qwen4_draft
