#include "draft.h"
#include "copy.h"
#include <algorithm>
#include <cstddef>

namespace muse_draft {
using namespace core;

Memory::Memory(Engine & engine, int room, bool own) {
    text = engine.room(sizeof(Copy) + (size_t(room) + 2*ROWS)*4);
    if (!own) return;
    core::Chat c(room);
    c.own(engine, {SHELF});
    table = c.tables[0]; held = c.held;
}

Draft::Draft(Engine & engine, const std::string & path, int room, Target t, int rows) : Model(engine, path, room, false), target(t) {
    expect("dflash.", {{"block_count", LAYERS}, {"block_size", PLACES}, {"embedding_length", WIDTH}, {"feed_forward_length", INNER}, {"attention.head_count", HEADS}, {"attention.head_count_kv", SHARED}, {"attention.key_length", HEAD},
        {"attention.value_length", HEAD}, {"attention.sliding_window", WINDOW}, {"attention.layer_norm_rms_epsilon", EPS}, {"attention.causal", 0}, {"rope.freq_base", ROPE}, {"conv_group_size", GROUP}, {"conv_kernel_size", 2},
        {"selector_rank", RANK}, {"selector_top_k", BEST}});
    expect("dflash.", "target_layers", std::vector<double>(TAKEN_LAYERS, TAKEN_LAYERS + TAKEN));
    expect("dflash.", "attention.sliding_window_pattern", std::vector<double>(LAYERS, 1));
    no_more({""}, LAYERS);
    need(file.numbers["tokenizer.ggml.mask_token_id"] == MASK, "the draft has another mask token");
    need(t.start["token_embd"].order == "file", "the draft reads the embedding in the order of the file");
    std::vector<core::Layer *> all;
    for (auto & l : layers) all.push_back(&l);
    fill(all, end, "");
    agree({&end}, {{"selector_hidden", {WIDTH, RANK}, "BF16"}, {"selector_predecessor", {RANK, TOKENS}, "BF16"}, {"selector_successor", {RANK, TOKENS}, "BF16"}, {"fc", {TAKEN*WIDTH, WIDTH}, "Q4_K"},
        {"enc.output_norm", {WIDTH}, "F32"}, {"output_norm", {WIDTH}, "F32"}});
    agree(all, {{"attn_conv_base", {WIDTH, 2, 2}, "F32"}, {"attn_conv_proj", {WIDTH, 4*GROUPS}, "BF16"}, {"ffn_conv_base", {WIDTH, 2, 2}, "F32"}, {"ffn_conv_proj", {WIDTH, 4*GROUPS}, "BF16"},
        {"attn_norm", {WIDTH}, "F32"}, {"ffn_norm", {WIDTH}, "F32"}, {"attn_q_norm", {HEAD}, "F32"}, {"attn_k_norm", {HEAD}, "F32"}, {"attn_q", {WIDTH, HEADS*HEAD}, "Q4_K"}, {"attn_k", {WIDTH, SHARED*HEAD}, "Q4_K"},
        {"attn_v", {WIDTH, SHARED*HEAD}, "Q4_K"}, {"attn_output", {HEADS*HEAD, WIDTH}, "Q4_K"}, {"ffn_gate", {WIDTH, INNER}, "Q4_K"}, {"ffn_up", {WIDTH, INNER}, "Q4_K"}, {"ffn_down", {INNER, WIDTH}, "Q4_K"}});
    engine.later = 0;
    engine.enough(filled);
    for (int i = 0; i < LAYERS; ++i) {
        auto & l = layers[i];
        keys[i] = choose("draft.keys", l);
        join[2*i] = choose("draft.join", l);
        attention[i] = choose("draft.attention", l);
        join[2*i + 1] = choose("draft.join", l);
        for (const char * w : {"attn_k", "attn_v"}) {           // both parts read them
            auto order = [&](const Choice * c) { for (int rows : {8, 4, 2, 1}) if (c->at[rows]) { auto it = c->at[rows]->orders.find(w); return it == c->at[rows]->orders.end() ? std::string("file") : it->second; } return std::string(); };
            need(order(keys[i]) == order(attention[i]), "draft.keys and draft.attention want another order of the same weights");
        }
        feed[i] = choose("draft.feed", l, "muse.feed");      // a draft may use fewer bits
        load(l);
    }
    fuse = choose("draft.fuse", end);
    take = choose("draft.take", end);
    start = choose("draft.start", end);
    join[2*LAYERS] = choose("draft.join", end);
    words = choose("draft.words", end);
    pairs = choose("draft.pairs", end);
    luck_way = choose("draft.luck", end);
    grow = choose("draft.grow", end);
    copy = choose("draft.copy", end);
    load(end);
    constexpr size_t ROW = size_t(WIDTH)*4;
    auto & p = places;
    std::vector<std::pair<Span *, size_t>> list = {{&p.stream, PLACES*ROW}, {&p.added, PLACES*ROW}, {&p.owed, PLACES*ROW}, {&p.input, PLACES*ROW}, {&p.input16, PLACES*ROW/2}, {&p.factor, PLACES*4}, {&p.sums, PLACES*ROW/256},
        {&p.scores, size_t(PLACES)*TOKENS*4}, {&p.scratch, Places::SCRATCH}, {&p.sum, ROWS*ROW}, {&p.fresh, size_t(LAYERS)*2*SHARED*ROWS*HEAD*2}, {&p.mix, size_t(2)*PLACES*4*GROUPS*4}, {&p.ids, PLACES*BEST*4}, {&p.unary, PLACES*BEST*4}, {&p.pairs, PLACES*BEST*BEST*4}};
    for (auto & s : taken) list.push_back({&s, size_t(rows)*ROW});
    plan(list);
    for (int k = 0; k < TAKEN; ++k) p.taken[k] = taken[k];
    p.soften = engine.chip.unit;
    gates = engine.room(size_t(TURNS)*CHATS*2*STEPS*12);
    p.raw = true;
}

bool Draft::small(const std::vector<uint8_t> & asks, int numbers, const std::vector<uint8_t> & table, int columns) {
    need(asks.size() == size_t(numbers)*WIDTH*2 && table.size() == size_t(TOKENS)*size_t(columns)/256*144, "the small table has another size than it says");
    const auto before = end.weights;
    const auto set = [&](const char * name, const char * type, int inputs, int outputs, const std::vector<uint8_t> & from) { Tensor t; t.type = type; t.ne[0] = inputs; t.ne[1] = outputs; end.weights[name] = t; raw[name] = from; };
    set("small_asks", "F16", WIDTH, numbers, asks); set("small_table", "Q4_K", columns, TOKENS, table);
    const Choice * found = choose("draft.words", end);
    auto & t = end.weights["small_table"];
    const auto order = std::find_if(orders().begin(), orders().end(), [&](const Order & o) { return t.order == o.name; });
    if (order == orders().end()) { end.weights = before; raw.clear(); return false; }          // the plain way reads no small table
    auto & a = end.weights["small_asks"];
    a.data.buffer = engine.room(asks.size()); memcpy(a.data.buffer.contents, asks.data(), asks.size());
    t.data.buffer = engine.room(order->bytes(t)); order->make(engine.chip, t, table.data(), (uint8_t *) t.data.buffer.contents);
    raw.clear();
    engine.ready->add({a.data.buffer, t.data.buffer});
    words = found;
    return true;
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
    for (int i = 0; i < LAYERS; ++i) part(e, keys[i], rows, layers[i], p);
}

void Draft::store(Encoder & e, const core::Places & check, const std::vector<Memory *> & chats, int skip, const Span * given) {
    const std::vector<int> counts(e.counts, e.counts + CHATS + 1);
    for (int i = 0; i < check.chats; ++i) for (int from = skip; from < check.guests[i].rows; from += ROWS) {
        const int n = std::min(ROWS, check.guests[i].rows - from);
        const size_t row = size_t(check.guests[i].row + from);
        // for the parts this is a check of one chat and n rows
        const Span all = e.checks;
        Places p = places;
        p.chats = 1;
        p.guests[0].rows = n;
        p.lines = check.lines + row*sizeof(Line);
        p.table[0] = chats[size_t(i)]->table;
        for (int k = 0; k < TAKEN; ++k) p.taken[k] = (given ? given[k] : taken[k]) + row*WIDTH*4;
        p.text = true;
        p.from = from;
        e.checks = all + size_t(i)*sizeof(Check);           // so its Check is number 0, and that of chat 0 is the same
        e.counts[0] = e.counts[1] = n;
        fresh(e, n, p);
        part(e, take, n, end, p);
        e.checks = all;
    }
    std::copy(counts.begin(), counts.end(), e.counts);
    e.chat(-1);
}

void Draft::guess(Encoder & e, const Trip & trip, int each, const std::vector<Memory *> & chats) {
    Places p = places;
    p.lines = trip.lines;
    p.chats = int(chats.size());
    for (int i = 0; i < p.chats; ++i) {
        p.guests[i].row = i*each; p.guests[i].rows = each;
        p.table[i] = chats[size_t(i)]->table;
        p.path[i] = trip.records + size_t(i)*Rounds::RECORD + offsetof(Record, path);
    }
    if (copies) {                                   // beside the first steps of `fresh`: they have nothing to do with each other
        for (int i = 0; i < p.chats; ++i) { p.record[i] = trip.records + size_t(i)*Rounds::RECORD; p.history[i] = {chats[size_t(i)]->text, 0}; }
        p.next = trip.next_lines;
        p.guesses = each;
        e.checks = trip.next_checks;
        e.chat(-1);
        copy->at[each]->encode(e, end, p, each);
    }
    e.checks = trip.checks;
    fresh(e, p.chats*each, p);
    e.checks = trip.next_checks;
    e.chat(-1);
    part(e, take, p.chats*each, end, p);
    aim(e, trip.next_checks, trip.next_lines, each, chats);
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
    Places p = places;
    p.guesses = each;
    const int count = each > 8 ? 16 : 8;            // a shorter tree never goes deeper than the pass
    const std::vector<int> counts(e.counts, e.counts + CHATS + 1);
    e.checks = checks;
    for (int i = 0; i < int(chats.size()); ++i) {
        p.chat = i;
        p.table[i] = chats[size_t(i)]->table;
        p.next = lines + size_t(i)*size_t(each)*sizeof(Line);
        e.counts[i + 1] = count;
        e.chat(i);
        blank(e, p.table[i], LAYERS, 2*SHARED, zeros(BLANK_STORED));
        if (!skip) e.wait();
        Encoder::Gate gate;
        if (skip && !engine.trace) {                // each submission under way has its own numbers
            gate.wanted = {gates, size_t((turn*CHATS + i)*2)*STEPS*12}; gate.real = gate.wanted + STEPS*12; gate.most = STEPS;
            e.step("draft.gate", "draft_gate", {gate.wanted, gate.real}, 1, STEPS);
            e.wait();
            e.gate = &gate;
        }
        pass(e, count, p);
        if (luck[i].cold) {
            p.cold = luck[i].cold; std::copy(luck[i].seed, luck[i].seed + 2, p.seed);
            part(e, luck_way, count, end, p);
        }
        part(e, grow, count, end, p);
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
    const auto before = [&](const Choice * joined, const Choice * next, const Layer & l, const char * norm) {
        p.norm = l[norm].data;
        p.input16.buffer = next->at[count] && next->at[count]->input16 ? given.input16.buffer : nil;
        part(e, joined, count, l, p);
        std::swap(p.stream, p.added);
        p.turn = 1 - p.turn;
        p.join = Places::MIDDLE;
        p.before = &l;
    };
    part(e, start, count, target.start, p);
    show("inp_noise_embd", -1, p.stream);
    for (int i = 0; i < LAYERS; ++i) {
        const auto & l = layers[i];
        p.second = false;
        before(join[2*i], attention[i], l, "attn_norm");
        if (i) show("l_out", i - 1, p.stream);
        show("attn_conv_in", i, p.input);
        part(e, attention[i], count, l, p);
        p.second = true;
        before(join[2*i + 1], feed[i], l, "ffn_norm");
        show("ffn_conv_in", i, p.input);
        part(e, feed[i], count, l, p);
        show("ffn_out", i, p.owed);
    }
    p.second = false;
    p.join = Places::LAST;
    p.norm = end["output_norm"].data;
    p.table_way = target.table->at[count];
    p.table_layer = &target.end;
    need(p.table_way, "the target's table has no way for the draft's places");
    p.input16.buffer = p.table_way->input16 || words->at[count]->input16 ? given.input16.buffer : nil;
    part(e, join[2*LAYERS], count, end, p);
    show("l_out", LAYERS - 1, p.added);
    show("result_norm", -1, p.input);
    part(e, words, count, end, p);
    part(e, pairs, count, end, p);
}

}  // namespace muse_draft
