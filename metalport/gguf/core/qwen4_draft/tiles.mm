// Qwen4's draft on fast chips without a matrix unit: the steps of tiles.metal.
//
// Attention's softmax has no maximum: a score is at most sqrt(128)*(largest weight of the query's norm)*(of the key's). Calculated from the file that is 86.0 in the worst layer.
#include "../qwen4_draft.h"
#include "../plain.h"

namespace qwen4_draft {
namespace {

using namespace core;
constexpr size_t F = 4;
constexpr MTLSize COLUMNS = {GROUPS, 1, 1}, WIDE = {512, 1, 1};
int sets(int rows) { return (rows + 7)/8; }

void q8(Encoder & e, const char * name, const Tensor & w, Span x, Span out, int to) {
    struct { int inputs, from, to; } a = {int(w.ne[0]), int(w.ne[0]), to};
    e.step(name, "qdraft_q8_tiles", {w.data, x, out}, groups(w.ne[1]/8, sets(e.rows)), WIDE, a);
}
Way tiles(const char * part, const char * name, std::vector<std::string> weights, std::vector<std::string> functions, Way::Encode encode) {
    return {part, name, false, 1, ROWS, false, {}, functions, [=](const Chip & c, const core::Layer & l) {
        if (!c.matrices || c.unit) return false;
        for (const auto & w : weights) { const auto it = l.weights.find(w); if (it == l.weights.end() || it->second.type != (w.find("conv") != std::string::npos ? "BF16" : "Q8_0")) return false; }
        return true;
    }, encode, 1e-2};
}

const Register fuse(tiles("qdraft.fuse", "qdraft.fuse.tiles", {"fc"}, {"qdraft_fuse_tiles", "qdraft_norm"}, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    e.step("qdraft.fuse", "qdraft_fuse_tiles", {end["fc"].data, p.taken[0], p.taken[1], p.taken[2], p.taken[3], p.taken[4], p.sum}, groups(WIDTH/8, sets(rows)), WIDE);
    e.wait();
    e.step("qdraft.fuse.norm", "qdraft_norm", {p.sum, end["enc.output_norm"].data, p.input}, groups(rows), COLUMNS);
})));
const Register keys(tiles("qdraft.keys", "qdraft.keys.tiles", {"attn_k", "attn_v"}, {"qdraft_q8_tiles", "qdraft_fresh"}, steps([](Encoder & e, const Layer & l, const Places & p, int) {
    constexpr int FEW = SHARED*HEAD;
    const Span both = p.scratch + size_t(l.number)*ROWS*2*FEW*F;
    if (!p.second) {        // the products of all layers run beside each other, then what follows
        q8(e, "qdraft.keys.k", l["attn_k"], p.input, both, 2*FEW);
        q8(e, "qdraft.keys.v", l["attn_v"], p.input, both + FEW*F, 2*FEW);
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
const Register join(tiles("qdraft.join", "qdraft.join.tiles", {"attn_conv_proj", "ffn_conv_proj"}, {"qdraft_join", "qdraft_bf16_tiles", "qdraft_conv"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const uint32_t owes = p.join != Places::FIRST;
    const Span mix = p.mix + size_t(p.turn)*PLACES*4*GROUPS*F, old = p.mix + size_t(1 - p.turn)*PLACES*4*GROUPS*F, normed = p.scratch;
    const Span base = owes ? (*p.before)[p.feed ? "attn_conv_base" : "ffn_conv_base"].data : p.stream;
    e.step("qdraft.join", "qdraft_join", {p.stream, owes ? p.owed : p.stream, old, base, p.norm, p.sum2, normed}, groups(rows), COLUMNS, owes);
    e.wait();
    e.step("qdraft.join.mix", "qdraft_bf16_tiles", {l[p.feed ? "ffn_conv_proj" : "attn_conv_proj"].data, normed, mix}, groups(4*GROUPS/8, sets(rows)), MTLSizeMake(256, 1, 1), int(4*GROUPS));
    e.wait();
    e.step("qdraft.join.conv", "qdraft_conv", {normed, mix, l[p.feed ? "ffn_conv_base" : "attn_conv_base"].data, p.input}, groups(rows), COLUMNS);
})));
const Register attention(tiles("qdraft.attention", "qdraft.attention.tiles", {"attn_q", "attn_k", "attn_v", "attn_output"}, {"qdraft_q8_tiles", "qdraft_ready", "qdraft_look"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    constexpr int ALL = HEADS*HEAD, FEW = SHARED*HEAD;
    const Span q = p.scratch, k = q + PLACES*ALL*F, v = k + PLACES*FEW*F, own = v + PLACES*FEW*F, out = own + size_t(HEADS + 2*SHARED)*16*HEAD*2;
    const int layer = l.number;
    q8(e, "qdraft.attention.q", l["attn_q"], p.input, q, ALL);
    q8(e, "qdraft.attention.k", l["attn_k"], p.input, k, FEW);
    q8(e, "qdraft.attention.v", l["attn_v"], p.input, v, FEW);
    e.wait();
    e.step("qdraft.attention.ready", "qdraft_ready", {q, k, v, l["attn_q_norm"].data, l["attn_k_norm"].data, own}, groups(HEADS + 2*SHARED, rows), LANES);
    e.wait();
    e.step("qdraft.attention.look", "qdraft_look", {own, p.table[p.chat], out}, groups(HEADS), MTLSizeMake(256, 1, 1), layer);
    e.wait();
    q8(e, "qdraft.attention.out", l["attn_output"], out, p.owed, WIDTH);
})));
const Register feed(tiles("qdraft.feed", "qdraft.feed.tiles", {"ffn_gate", "ffn_up", "ffn_down"}, {"qdraft_glu_tiles", "qdraft_q8_tiles"}, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    e.step("qdraft.feed.glu", "qdraft_glu_tiles", {l["ffn_gate"].data, l["ffn_up"].data, p.input, p.scratch}, groups(INNER/8, sets(rows)), WIDE);
    e.wait();
    q8(e, "qdraft.feed.down", l["ffn_down"], p.scratch, p.owed, WIDTH);
})));

}  // namespace
}  // namespace qwen4_draft
