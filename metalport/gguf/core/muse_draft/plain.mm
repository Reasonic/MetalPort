// The plain way of every part of Muse's draft. Kernels in plain.metal.
#include "../muse_draft.h"

namespace muse_draft {
namespace {

using core::Encoder, core::Chip, core::Way, core::Register;
struct Product { uint32_t inputs, step, from, to, add; };
size_t row_of(const core::Tensor & w, int64_t inputs) { return size_t(w.type == "BF16" ? inputs*2 : inputs/256*144); }
void product(Encoder & e, const char * name, const core::Tensor & w, Span x, Span out, uint32_t to = 0) {
    const auto inputs = uint32_t(w.ne[0]), outputs = uint32_t(w.ne[1]);
    e.step(name, w.type == "BF16" ? "draft_product_BF16" : "draft_product_Q4_K", {w.data, x, out}, MTLSizeMake(outputs, 1, 1), MTLSizeMake(32, 1, 1), Product{inputs, uint32_t(row_of(w, inputs)), inputs, to ? to : outputs, 0});
}
bool anywhere(const Chip &, const core::Layer &) { return true; }
Way plain(const char * part, const char * name, std::vector<std::string> functions, Way::Encode encode) {
    for (const char * f : {"draft_product_BF16", "draft_product_Q4_K"}) functions.push_back(f);
    return {part, name, false, 1, ROWS, false, {}, functions, anywhere, encode, 1e-2};
}
const MTLSize COLUMNS = MTLSizeMake(GROUPS, 1, 1), ONE = MTLSizeMake(32, 1, 1);

// fc is five matrices beside each other, one for each layer of the target. The norm of the sum goes to `input`, which draft.keys reads.
Register fuse(plain("draft.fuse", "draft.fuse.plain", {"draft_norm"}, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    const auto & fc = end["fc"];
    for (uint32_t k = 0; k < TAKEN; ++k) {
        e.step("draft fuse", "draft_product_Q4_K", {fc.data + row_of(fc, WIDTH)*size_t(k), p.taken[k], p.sum}, MTLSizeMake(WIDTH, 1, 1), ONE, Product{WIDTH, uint32_t(row_of(fc, fc.ne[0])), WIDTH, WIDTH, k > 0});
        e.wait();
    }
    e.step("draft sum norm", "draft_norm", {p.sum, end["enc.output_norm"].data, p.input}, MTLSizeMake(size_t(rows), 1, 1), COLUMNS);
})));
// One layer's keys and values
Register keys(plain("draft.keys", "draft.keys.plain", {"draft_fresh"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    product(e, "draft keys", l["attn_k"], p.input, p.scratch, 2*SHARED*HEAD);
    product(e, "draft values", l["attn_v"], p.input, p.scratch + SHARED*HEAD*4, 2*SHARED*HEAD);
    e.wait();
    const auto layer = uint32_t(l.number);
    e.step("draft fresh", "draft_fresh", {p.scratch, l["attn_k_norm"].data, p.depth, p.fresh}, MTLSizeMake(2*SHARED, size_t(rows), 1), ONE, layer);
})));
Register take(plain("draft.take", "draft.take.plain", {"draft_take"}, steps([](Encoder & e, const Layer &, const Places & p, int) {
    e.step("draft take", "draft_take", {p.fresh, p.path, p.table}, MTLSizeMake(LAYERS*2*SHARED, ROWS, 1), ONE);
})));
Register start(plain("draft.start", "draft.start.plain", {"draft_start"}, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    e.step("draft start", "draft_start", {end["token_embd"].data, p.tokens, p.stream}, rows, 32);
})));
Register join(plain("draft.join", "draft.join.plain", {"draft_join", "draft_conv"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const bool last = p.join == Places::LAST;
    const uint32_t owes = p.join != Places::FIRST;
    const Span mix = p.mix + size_t(p.turn)*PLACES*4*GROUPS*4, old = p.mix + size_t(1 - p.turn)*PLACES*4*GROUPS*4, normed = last ? p.input : p.scratch;
    const Span base = owes ? (*p.before)[p.second ? "attn_conv_base" : "ffn_conv_base"].data : p.stream;      // before feed the attention is owed, otherwise the layer before's feed
    const MTLSize groups = MTLSizeMake(size_t(rows), 1, 1);
    e.step("draft join", "draft_join", {p.stream, owes ? p.owed : p.stream, old, base, p.norm, p.added, normed}, groups, COLUMNS, owes);
    if (last) return;
    e.wait();
    product(e, "draft mix", l[p.second ? "ffn_conv_proj" : "attn_conv_proj"], normed, mix);
    e.wait();
    e.step("draft conv", "draft_conv", {normed, mix, l[p.second ? "ffn_conv_base" : "attn_conv_base"].data, p.input}, groups, COLUMNS);
})));
Register attention(plain("draft.attention", "draft.attention.plain", {"draft_attention"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const Span q = p.scratch, k = q + PLACES*HEADS*HEAD*4, v = k + PLACES*SHARED*HEAD*4, out = v + PLACES*SHARED*HEAD*4;
    product(e, "draft q", l["attn_q"], p.input, q);
    product(e, "draft k", l["attn_k"], p.input, k);
    product(e, "draft v", l["attn_v"], p.input, v);
    e.wait();
    const auto layer = uint32_t(l.number);
    e.step("draft attention", "draft_attention", {q, k, v, l["attn_q_norm"].data, l["attn_k_norm"].data, p.table, out}, MTLSizeMake(HEADS, size_t(rows), 1), ONE, layer);
    e.wait();
    product(e, "draft out", l["attn_output"], out, p.owed);
})));
Register feed(plain("draft.feed", "draft.feed.plain", {"draft_glu"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const Span gate = p.scratch, up = gate + PLACES*INNER*4, out = up + PLACES*INNER*4;
    product(e, "draft gate", l["ffn_gate"], p.input, gate);
    product(e, "draft up", l["ffn_up"], p.input, up);
    e.wait();
    e.step("draft glu", "draft_glu", {gate, up, out}, rows*INNER/64/8, 8);
    e.wait();
    product(e, "draft down", l["ffn_down"], out, p.owed);
})));
Register table(plain("draft.table", "draft.table.plain", {}, steps([](Encoder & e, const Layer & end, const Places & p, int) { product(e, "draft table", end["output"], p.input, p.scores); })));
Register best(plain("draft.best", "draft.best.plain", {"draft_best", "draft_pairs"}, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    const Span unary = p.scratch, gate = p.scratch + PLACES*BEST*4;
    const MTLSize groups = MTLSizeMake(size_t(rows), 1, 1);
    const auto columns = uint32_t(TOKENS);
    e.step("draft best", "draft_best", {p.scores, p.ids, unary}, groups, MTLSizeMake(1024, 1, 1), columns);
    product(e, "draft pair gate", end["selector_hidden"], p.input, gate);
    e.wait();
    e.step("draft pairs", "draft_pairs", {p.ids, unary, gate, end["selector_predecessor"].data, end["selector_successor"].data, p.tokens, p.pairs}, groups, MTLSizeMake(BEST*32, 1, 1));
})));

}  // namespace
}  // namespace muse_draft
