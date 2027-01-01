// The plain way of every part of Muse's draft, except feed and table, which are the target's own. Kernels in plain.metal and grow.metal.
#include "../muse_draft.h"
#include "../plain.h"
#include "../round.h"
#include "copy.h"
#include <cstddef>

namespace muse_draft {
namespace {

using core::Encoder, core::Way, core::Register, core::groups, core::LANES;
constexpr MTLSize COLUMNS = {GROUPS, 1, 1};

// Like core::product, but a SIMD group calculates all rows, and it can add to what is there. to: how many of the outputs
struct Product { uint32_t inputs, step, from, to, add; };
size_t row_of(const core::Tensor & w, int64_t inputs) { return size_t(w.type == "BF16" ? inputs*2 : inputs/256*144); }
void product(Encoder & e, const char * name, const core::Tensor & w, Span x, Span out, uint32_t to = 0) {
    const auto inputs = uint32_t(w.ne[0]), outputs = uint32_t(w.ne[1]);
    e.step(name, ("draft_product_" + w.type).c_str(), {w.data, x, out}, groups(outputs), LANES, Product{inputs, uint32_t(row_of(w, inputs)), inputs, to ? to : outputs, 0});
}
Way plain(const char * part, const char * name, std::vector<std::string> functions, Way::Encode encode) {
    for (const char * f : {"draft_product_BF16", "draft_product_Q4_K"}) functions.push_back(f);
    return {part, name, false, 1, ROWS, false, {}, functions, core::always, encode, 1e-2};
}

// fc is five matrices beside each other, one for each layer of the target. The norm of the sum goes to `input`, which draft.keys reads.
Register fuse(plain("draft.fuse", "draft.fuse.plain", {"draft_norm", "muse_plain_half"}, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    const auto & fc = end["fc"];
    for (uint32_t k = 0; k < TAKEN; ++k) {
        e.step("draft.fuse", ("draft_product_" + fc.type).c_str(), {fc.data + row_of(fc, WIDTH)*size_t(k), p.taken[k], p.sum}, groups(WIDTH), LANES, Product{WIDTH, uint32_t(row_of(fc, fc.ne[0])), WIDTH, WIDTH, k > 0});
        e.wait();
    }
    e.step("draft.fuse.norm", "draft_norm", {p.sum, end["enc.output_norm"].data, p.input}, groups(rows), COLUMNS);
    if (!p.input16.buffer) return;
    e.wait();
    e.step("draft.fuse.half", "muse_plain_half", {p.input, p.input16, p.factor, p.sums}, groups(rows, WIDTH/256), LANES);
})));
// One layer's keys and values, of all chats
Register keys(plain("draft.keys", "draft.keys.plain", {"draft_fresh"}, steps([](Encoder & e, const Layer & l, const Places & p, int) {
    product(e, "draft.keys.k", l["attn_k"], p.input, p.scratch, 2*SHARED*HEAD);
    product(e, "draft.keys.v", l["attn_v"], p.input, p.scratch + SHARED*HEAD*4, 2*SHARED*HEAD);
    e.wait();
    const auto layer = uint32_t(l.number);
    for (int i = 0; i < p.chats; ++i) {
        const size_t row = size_t(p.guests[i].row);
        e.chat(i);
        e.step("draft.keys.fresh", "draft_fresh", {p.scratch + row*2*SHARED*HEAD*4, l["attn_k_norm"].data, p.lines + row*sizeof(core::Line), p.fresh + row*HEAD*2}, groups(2*SHARED, p.guests[i].rows), LANES, layer);
    }
    e.chat(-1);
})));
Register take(plain("draft.take", "draft.take.plain", {"draft_take"}, steps([](Encoder & e, const Layer &, const Places & p, int) {
    struct { uint32_t text, from, count; } a = {p.text, uint32_t(p.from), 0};
    for (int i = 0; i < p.chats; ++i) {
        a.count = uint32_t(p.guests[i].rows);
        e.chat(i);
        e.step("draft.take", "draft_take", {p.fresh + size_t(p.guests[i].row)*HEAD*2, p.text ? p.fresh : p.path[i], p.table[i]}, groups(LAYERS*2*SHARED, p.guests[i].rows), LANES, a);
    }
    e.chat(-1);
})));
Register start(plain("draft.start", "draft.start.plain", {"draft_start"}, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    e.step("draft.start", "draft_start", {end["token_embd"].data, p.next, p.stream}, groups(rows), LANES);
})));
Register join(plain("draft.join", "draft.join.plain", {"draft_join", "draft_conv", "muse_plain_half"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const bool last = p.join == Places::LAST;
    const uint32_t owes = p.join != Places::FIRST;
    const Span mix = p.mix + size_t(p.turn)*PLACES*4*GROUPS*4, old = p.mix + size_t(1 - p.turn)*PLACES*4*GROUPS*4, normed = last ? p.input : p.scratch;
    const Span base = owes ? (*p.before)[p.second ? "attn_conv_base" : "ffn_conv_base"].data : p.stream;      // before feed the attention is owed, otherwise the layer before's feed
    e.step("draft.join", "draft_join", {p.stream, owes ? p.owed : p.stream, old, base, p.norm, p.added, normed}, groups(rows), COLUMNS, owes);
    e.wait();
    if (!last) {
        product(e, "draft.join.mix", l[p.second ? "ffn_conv_proj" : "attn_conv_proj"], normed, mix);
        e.wait();
        e.step("draft.join.conv", "draft_conv", {normed, mix, l[p.second ? "ffn_conv_base" : "attn_conv_base"].data, p.input}, groups(rows), COLUMNS);
        e.wait();
    }
    if (p.input16.buffer) e.step("draft.join.half", "muse_plain_half", {p.input, p.input16, p.factor, p.sums}, groups(rows, WIDTH/256), LANES);
})));
Register attention(plain("draft.attention", "draft.attention.plain", {"draft_attention"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const Span q = p.scratch, k = q + PLACES*HEADS*HEAD*4, v = k + PLACES*SHARED*HEAD*4, out = v + PLACES*SHARED*HEAD*4;
    product(e, "draft.attention.q", l["attn_q"], p.input, q);
    product(e, "draft.attention.k", l["attn_k"], p.input, k);
    product(e, "draft.attention.v", l["attn_v"], p.input, v);
    e.wait();
    const auto layer = uint32_t(l.number);
    e.step("draft.attention.look", "draft_attention", {q, k, v, l["attn_q_norm"].data, l["attn_k_norm"].data, p.table[p.chat], out}, groups(HEADS, rows), LANES, layer);
    e.wait();
    product(e, "draft.attention.out", l["attn_output"], out, p.owed);
})));
Register words(plain("draft.words", "draft.words.plain", {"draft_best"}, steps([](Encoder & e, const Layer &, const Places & p, int rows) {
    e.round = p.table_way->round;
    p.table_way->encode(e, *p.table_layer, p, rows);
    e.round = 1;
    e.wait();
    const uint32_t columns[2] = {TOKENS, TOKENS};
    e.step("draft.words.best", "draft_best", {p.scores, p.ids, p.unary}, groups(rows), MTLSizeMake(1024, 1, 1), columns);
})));
Register pairs(plain("draft.pairs", "draft.pairs.plain", {"draft_pairs"}, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    const Span gate = p.scratch;
    product(e, "draft.pairs.gate", end["selector_hidden"], p.input, gate);
    e.wait();
    e.step("draft.pairs", "draft_pairs", {p.ids, p.unary, gate, end["selector_predecessor"].data, end["selector_successor"].data, p.next, p.pairs}, groups(rows), MTLSizeMake(BEST*32, 1, 1));
})));
struct Luck { uint32_t cold, seed0, seed1; };
Register luck(plain("draft.luck", "draft.luck.plain", {"draft_luck"}, steps([](Encoder & e, const Layer &, const Places & p, int rows) {
    e.step("draft.luck", "draft_luck", {p.ids, p.pairs}, groups(rows), LANES, Luck{p.cold, p.seed[0], p.seed[1]});
})));
// The next Checks are buffer 0. p.next: the first line of chat 0
struct CopyUse { uint32_t rows, control; };
Register copy(plain("draft.copy", "draft.copy.plain", {"draft_copy", "draft_gate"}, steps([](Encoder & e, const Layer &, const Places & p, int) {
    for (int i = 0; i < p.chats; ++i) {
        e.chat(i);
        e.step("draft.copy", "draft_copy", {e.check, p.record[i] + offsetof(core::Record, tokens), p.next + size_t(p.guests[i].row)*sizeof(core::Line), p.history[i], p.history[i] + sizeof(Copy)}, groups(1), {512, 1, 1}, CopyUse{uint32_t(p.guesses), CONTROL});
    }
    e.chat(-1);
})));
// The next Check is buffer 0, and written too: its number of rows
struct Grow { uint32_t rows, places, soften; };
Register grow(plain("draft.grow", "draft.grow.plain", {"draft_grow"}, steps([](Encoder & e, const Layer &, const Places & p, int rows) {
    e.step("draft.grow", "draft_grow", {p.ids, p.pairs, p.next, e.check}, groups(1), {1, 1, 1}, Grow{uint32_t(p.guesses), uint32_t(rows), uint32_t(p.soften)});
})));

}  // namespace
}  // namespace muse_draft
