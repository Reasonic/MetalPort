// The plain way of every part of Qwen4's draft. Kernels in plain.metal and chain.metal; products, the 16 best words, pairs and noise are those of muse_draft/plain.metal.
#include "../qwen4_draft.h"
#include "../plain.h"

namespace qwen4_draft {
namespace {

using core::Encoder, core::Way, core::Register, core::groups, core::LANES;
constexpr MTLSize COLUMNS = {GROUPS, 1, 1};
constexpr size_t F = 4;

struct Product { uint32_t inputs, step, from, to, add; };
size_t row_of(const core::Tensor & w, int64_t inputs) { return size_t(w.type == "BF16" ? inputs*2 : w.type == "Q8_0" ? inputs/32*34 : inputs/256*144); }
void product(Encoder & e, const char * name, const core::Tensor & w, Span x, Span out, uint32_t to = 0) {
    const auto inputs = uint32_t(w.ne[0]), outputs = uint32_t(w.ne[1]);
    e.step(name, ("draft_product_" + w.type).c_str(), {w.data, x, out}, groups(outputs), LANES, Product{inputs, uint32_t(row_of(w, inputs)), inputs, to ? to : outputs, 0});
}
Way plain(const char * part, const char * name, std::vector<std::string> functions, Way::Encode encode) {
    for (const char * f : {"draft_product_BF16", "draft_product_Q8_0", "draft_product_Q4_K"}) functions.push_back(f);
    return {part, name, false, 1, ROWS, false, {}, functions, core::always, encode, 1e-2};
}

Register fuse(plain("qdraft.fuse", "qdraft.fuse.plain", {"qdraft_norm", "qdraft_half"}, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    const auto & fc = end["fc"];
    for (uint32_t k = 0; k < TAKEN; ++k) {
        e.step("qdraft.fuse", ("draft_product_" + fc.type).c_str(), {fc.data + row_of(fc, WIDTH)*size_t(k), p.taken[k], p.sum}, groups(WIDTH), LANES, Product{WIDTH, uint32_t(row_of(fc, fc.ne[0])), WIDTH, WIDTH, k > 0});
        e.wait();
    }
    e.step("qdraft.fuse.norm", "qdraft_norm", {p.sum, end["enc.output_norm"].data, p.input}, groups(rows), COLUMNS);
    if (!p.input16.buffer) return;
    e.wait();
    e.step("qdraft.fuse.half", "qdraft_half", {p.input, p.input16}, groups(rows*WIDTH/32), LANES);
})));
Register keys(plain("qdraft.keys", "qdraft.keys.plain", {"qdraft_fresh"}, steps([](Encoder & e, const Layer & l, const Places & p, int) {
    const Span both = p.scratch + size_t(l.number)*ROWS*2*SHARED*HEAD*F;
    if (!p.second) {
        product(e, "qdraft.keys.k", l["attn_k"], p.input, both, 2*SHARED*HEAD);
        product(e, "qdraft.keys.v", l["attn_v"], p.input, both + SHARED*HEAD*F, 2*SHARED*HEAD);
        return;
    }
    const auto layer = uint32_t(l.number);
    for (int i = 0; i < p.chats; ++i) {
        const size_t row = size_t(p.guests[i].row);
        e.chat(i);
        e.step("qdraft.keys.fresh", "qdraft_fresh", {both + row*2*SHARED*HEAD*F, l["attn_k_norm"].data, p.lines + row*sizeof(core::Line), p.fresh + row*HEAD*2}, groups(2*SHARED, p.guests[i].rows), LANES, layer);
    }
    e.chat(-1);
})));
Register take(plain("qdraft.take", "qdraft.take.plain", {"qdraft_take"}, steps([](Encoder & e, const Layer &, const Places & p, int) {
    struct { uint32_t text, from, count; } a = {p.text, uint32_t(p.from), 0};
    for (int i = 0; i < p.chats; ++i) {
        a.count = uint32_t(p.guests[i].rows);
        e.chat(i);
        e.step("qdraft.take", "qdraft_take", {p.fresh + size_t(p.guests[i].row)*HEAD*2, p.table[i]}, groups(LAYERS*2*SHARED, p.guests[i].rows), LANES, a);
    }
    e.chat(-1);
})));
Register start(plain("qdraft.start", "qdraft.start.plain", {"qdraft_start_Q5_K", "qdraft_start_Q4_K"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const auto & w = l["token_embd"];
    e.step("qdraft.start", ("qdraft_start_" + w.type).c_str(), {w.data, p.next, p.stream}, groups(rows), LANES);
})));
Register join(plain("qdraft.join", "qdraft.join.plain", {"qdraft_join", "qdraft_conv", "qdraft_half"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const bool last = p.join == Places::LAST;
    const uint32_t owes = p.join != Places::FIRST;
    const Span mix = p.mix + size_t(p.turn)*PLACES*4*GROUPS*F, old = p.mix + size_t(1 - p.turn)*PLACES*4*GROUPS*F, normed = last ? p.input : p.scratch;
    const Span base = owes ? (*p.before)[p.feed ? "attn_conv_base" : "ffn_conv_base"].data : p.stream;
    e.step("qdraft.join", "qdraft_join", {p.stream, owes ? p.owed : p.stream, old, base, p.norm, p.sum2, normed}, groups(rows), COLUMNS, owes);
    e.wait();
    if (!last) {
        product(e, "qdraft.join.mix", l[p.feed ? "ffn_conv_proj" : "attn_conv_proj"], normed, mix);
        e.wait();
        e.step("qdraft.join.conv", "qdraft_conv", {normed, mix, l[p.feed ? "ffn_conv_base" : "attn_conv_base"].data, p.input}, groups(rows), COLUMNS);
        e.wait();
    }
    if (p.input16.buffer) e.step("qdraft.join.half", "qdraft_half", {p.input, p.input16}, groups(rows*WIDTH/32), LANES);
})));
Register attention(plain("qdraft.attention", "qdraft.attention.plain", {"qdraft_attention"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const Span q = p.scratch, k = q + PLACES*HEADS*HEAD*F, v = k + PLACES*SHARED*HEAD*F, out = v + PLACES*SHARED*HEAD*F;
    product(e, "qdraft.attention.q", l["attn_q"], p.input, q);
    product(e, "qdraft.attention.k", l["attn_k"], p.input, k);
    product(e, "qdraft.attention.v", l["attn_v"], p.input, v);
    e.wait();
    const auto layer = uint32_t(l.number);
    e.step("qdraft.attention.look", "qdraft_attention", {q, k, v, l["attn_q_norm"].data, l["attn_k_norm"].data, p.table[p.chat], out}, groups(HEADS, rows), LANES, layer);
    e.wait();
    product(e, "qdraft.attention.out", l["attn_output"], out, p.owed);
})));
Register feed(plain("qdraft.feed", "qdraft.feed.plain", {"draft_glu"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const Span gate = p.scratch, up = gate + PLACES*INNER*F, both = up + PLACES*INNER*F;
    product(e, "qdraft.feed.gate", l["ffn_gate"], p.input, gate);
    product(e, "qdraft.feed.up", l["ffn_up"], p.input, up);
    e.wait();
    e.step("qdraft.feed.glu", "draft_glu", {gate, up, both}, groups(rows*INNER/64/32), LANES);
    e.wait();
    product(e, "qdraft.feed.down", l["ffn_down"], both, p.owed);
})));
Register words(plain("qdraft.words", "qdraft.words.plain", {"draft_best"}, steps([](Encoder & e, const Layer &, const Places & p, int rows) {
    e.round = p.table_way->round;
    p.table_way->encode(e, *p.table_layer, p, rows);
    e.round = 1;
    e.wait();
    const uint32_t columns[2] = {uint32_t(p.words), TOKENS};
    e.step("qdraft.words.best", "draft_best", {p.scores, p.ids, p.unary}, groups(rows), MTLSizeMake(1024, 1, 1), columns);
})));
Register pairs(plain("qdraft.pairs", "qdraft.pairs.plain", {"draft_pairs"}, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    product(e, "qdraft.pairs.gate", end["selector_hidden"], p.input, p.scratch);
    e.wait();
    e.step("qdraft.pairs", "draft_pairs", {p.ids, p.unary, p.scratch, end["selector_predecessor"].data, end["selector_successor"].data, p.next, p.pairs}, groups(rows), MTLSizeMake(BEST*32, 1, 1));
})));

}  // namespace
}  // namespace qwen4_draft
