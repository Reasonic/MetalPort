// Qwen4's draft on an M5: the large products on the matrix unit (unit.metal), attention and the rest as in tiles.mm. The products read FP16; only the norms and convolutions are FP32.
#include "../qwen4_draft.h"
#include "../plain.h"

namespace qwen4_draft {
namespace {

using namespace core;
constexpr size_t F = 4;
constexpr MTLSize COLUMNS = {GROUPS, 1, 1}, FOUR = {128, 1, 1};

void q8(Encoder & e, const char * name, const Tensor & w, Span x, Span out, int to) {
    struct { int inputs, from, to; } a = {int(w.ne[0]), int(w.ne[0]), to};
    e.step(name, "qdraft_q8_unit", {w.data, x, out}, groups(w.ne[1]/32), FOUR, a);
}
void half(Encoder & e, const char * name, Span x, Span out, int64_t values) { e.step(name, "qdraft_half", {x, out}, groups(values/32), LANES); }
Way unit(const char * part, const char * name, bool input16, std::vector<std::string> weights, std::vector<std::string> functions, Way::Encode encode) {
    return {part, name, false, 1, ROWS, input16, {}, functions, [=](const Chip & c, const core::Layer & l) {
        if (!c.unit) return false;
        for (const auto & w : weights) { const auto it = l.weights.find(w); if (it == l.weights.end() || it->second.type != (w.find("conv") != std::string::npos ? "BF16" : "Q8_0")) return false; }
        return true;
    }, encode, 1e-2};
}

const Register fuse(unit("qdraft.fuse", "qdraft.fuse.unit", false, {"fc"}, {"qdraft_fuse_unit", "qdraft_norm", "qdraft_half"}, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    for (int k = 0; k < TAKEN; ++k) half(e, "qdraft.fuse.inputs", p.taken[k], p.scratch + size_t(k)*ROWS*WIDTH*2, int64_t(rows)*WIDTH);
    e.wait();
    e.step("qdraft.fuse", "qdraft_fuse_unit", {end["fc"].data, p.scratch, p.sum}, groups(WIDTH/32), FOUR);
    e.wait();
    e.step("qdraft.fuse.norm", "qdraft_norm", {p.sum, end["enc.output_norm"].data, p.input}, groups(rows), COLUMNS);
    if (!p.input16.buffer) return;
    e.wait();
    half(e, "qdraft.fuse.half", p.input, p.input16, int64_t(rows)*WIDTH);
})));
const Register keys(unit("qdraft.keys", "qdraft.keys.unit", true, {"attn_k", "attn_v"}, {"qdraft_q8_unit", "qdraft_fresh"}, steps([](Encoder & e, const Layer & l, const Places & p, int) {
    constexpr int FEW = SHARED*HEAD;
    const Span both = p.scratch + size_t(l.number)*ROWS*2*FEW*F;
    if (!p.second) {
        q8(e, "qdraft.keys.k", l["attn_k"], p.input16, both, 2*FEW);
        q8(e, "qdraft.keys.v", l["attn_v"], p.input16, both + FEW*F, 2*FEW);
        return;
    }
    const auto layer = uint32_t(l.number);
    for (int i = 0; i < p.chats; ++i) {
        const size_t row = size_t(p.guests[i].row);
        e.chat(i);
        e.step("qdraft.keys.fresh", "qdraft_fresh", {both + row*2*FEW*F, l["attn_k_norm"].data, p.lines + row*sizeof(Line), p.fresh + row*HEAD*2}, groups(2*SHARED, p.guests[i].rows), LANES, layer);
    }
    e.chat(-1);
})));
const Register join(unit("qdraft.join", "qdraft.join.unit", false, {"attn_conv_proj", "ffn_conv_proj"}, {"qdraft_join", "qdraft_half", "qdraft_bf16_unit", "qdraft_conv"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const uint32_t owes = p.join != Places::FIRST;
    const Span mix = p.mix + size_t(p.turn)*PLACES*4*GROUPS*F, old = p.mix + size_t(1 - p.turn)*PLACES*4*GROUPS*F, normed = p.scratch, small = normed + size_t(PLACES)*WIDTH*F;
    const Span base = owes ? (*p.before)[p.feed ? "attn_conv_base" : "ffn_conv_base"].data : p.stream;
    e.step("qdraft.join", "qdraft_join", {p.stream, owes ? p.owed : p.stream, old, base, p.norm, p.sum2, normed}, groups(rows), COLUMNS, owes);
    e.wait();
    half(e, "qdraft.join.small", normed, small, int64_t(rows)*WIDTH);
    e.wait();
    e.step("qdraft.join.mix", "qdraft_bf16_unit", {l[p.feed ? "ffn_conv_proj" : "attn_conv_proj"].data, small, mix}, groups(4*GROUPS/32), FOUR, int(4*GROUPS));
    e.wait();
    e.step("qdraft.join.conv", "qdraft_conv", {normed, mix, l[p.feed ? "ffn_conv_base" : "attn_conv_base"].data, p.input}, groups(rows), COLUMNS);
    if (!p.input16.buffer) return;
    e.wait();
    half(e, "qdraft.join.half", p.input, p.input16, int64_t(rows)*WIDTH);
})));
const Register attention(unit("qdraft.attention", "qdraft.attention.unit", true, {"attn_q", "attn_k", "attn_v", "attn_output"}, {"qdraft_q8_unit", "qdraft_ready", "qdraft_look", "qdraft_half"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    constexpr int ALL = HEADS*HEAD, FEW = SHARED*HEAD;
    const Span q = p.scratch, k = q + PLACES*ALL*F, v = k + PLACES*FEW*F, own = v + PLACES*FEW*F, out = own + size_t(HEADS + 2*SHARED)*16*HEAD*2, small = out + PLACES*ALL*F;
    const int layer = l.number;
    q8(e, "qdraft.attention.q", l["attn_q"], p.input16, q, ALL);
    q8(e, "qdraft.attention.k", l["attn_k"], p.input16, k, FEW);
    q8(e, "qdraft.attention.v", l["attn_v"], p.input16, v, FEW);
    e.wait();
    e.step("qdraft.attention.ready", "qdraft_ready", {q, k, v, l["attn_q_norm"].data, l["attn_k_norm"].data, own}, groups(HEADS + 2*SHARED, rows), LANES);
    e.wait();
    e.step("qdraft.attention.look", "qdraft_look", {own, p.table[p.chat], out}, groups(HEADS), MTLSizeMake(256, 1, 1), layer);
    e.wait();
    half(e, "qdraft.attention.small", out, small, int64_t(rows)*ALL);
    e.wait();
    q8(e, "qdraft.attention.out", l["attn_output"], small, p.owed, WIDTH);
})));
const Register feed(unit("qdraft.feed", "qdraft.feed.unit", true, {"ffn_gate", "ffn_up", "ffn_down"}, {"qdraft_glu_unit", "qdraft_q8_unit"}, steps([](Encoder & e, const Layer & l, const Places & p, int) {
    e.step("qdraft.feed.glu", "qdraft_glu_unit", {l["ffn_gate"].data, l["ffn_up"].data, p.input16, p.scratch}, groups(INNER/32), MTLSizeMake(256, 1, 1));
    e.wait();
    q8(e, "qdraft.feed.down", l["ffn_down"], p.scratch, p.owed, WIDTH);
})));

}  // namespace
}  // namespace qwen4_draft
