// Muse's draft for chips with SIMD matrices: the steps of tiles.metal, and the order of the convolutions' weights.
//
// Rounded: the inputs of the large products, queries, keys and attention's result to FP16. The largest numbers are far inside FP16, as in the target.
// The softmax has no maximum: queries and keys have the length sqrt(128) times their norm's weights, so a score is at most sqrt(128)*(largest weight of q)*(of k).
// Calculated from the file of Muse Glimmer 1.5 30B's draft that is 42.3 in all layers, and exp stays inside FP32 up to 88.
#include "../muse_draft.h"
#include "../plain.h"
#include <cstring>
#include <dispatch/dispatch.h>

namespace muse_draft {
namespace {

using namespace core;
constexpr const char * Q4 = "q4.tiles16", * MIX = "bf16.tiles16";
constexpr MTLSize EIGHT = {256, 1, 1}, COLUMNS = {GROUPS, 1, 1};
struct To { int outputs, to; };                         // of the target's products in muse/attention.metal

// bf16.tiles16: a tile is 16 outputs x 256 inputs, 8,192 bytes. For each 32 inputs 32 threads x 16 weights: [outputs fm, 8 + fm][inputs 4*fn.., 4*fn + 4..][4]. Tiles go along the inputs first.
template<bool BACK> void tiles(const Tensor & t, const uint8_t * from, uint8_t * to) {
    const size_t inputs = size_t(t.ne[0]), blocks = inputs/256;
    dispatch_apply(size_t(t.ne[1])/16, DISPATCH_APPLY_AUTO, ^(size_t m) {
        for (size_t b = 0; b < blocks; ++b) for (size_t p = 0; p < 8; ++p) for (size_t lane = 0; lane < 32; ++lane) {
            const size_t fm = ((lane/4) & 4) + (lane/2)%4, fn = ((lane/4) & 2)*2 + (lane%2)*2;
            for (size_t h = 0; h < 2; ++h) for (size_t e = 0; e < 2; ++e) {
                const size_t tile = ((((m*blocks + b)*8 + p)*32 + lane)*4 + h*2 + e)*8, file = ((m*16 + h*8 + fm)*inputs + b*256 + p*32 + 4*(fn + e))*2;
                if (BACK) memcpy(to + file, from + tile, 8); else memcpy(to + tile, from + file, 8);
            }
        }
    });
}
const bool added = (orders().push_back({MIX, [](const Tensor & t) { return size_t(t.ne[0]*t.ne[1])*2; },
    [](const Chip &, const Tensor & t, const uint8_t * file, uint8_t * to) { tiles<false>(t, file, to); }, [](const Chip &, const Tensor & t, const uint8_t * from, uint8_t * file) { tiles<true>(t, from, file); },
    [](const Tensor & t, const uint8_t *) { return t.type == "BF16" && t.ne[0] == WIDTH && t.ne[1] == 4*GROUPS && t.ne[2] == 1; }}), true);

bool matrices(const Chip & c, const core::Layer &) { return c.matrices; }

const Register fuse({"draft.fuse", "draft.fuse.tiles", false, 1, ROWS, false, {{"fc", Q4}}, {"dt_inputs", "mu_fuse", "draft_norm", "muse_plain_half"}, matrices, steps([](Encoder & e, const Layer & end, const Places & p, int rows) {
    const Span text = p.scratch, factor = text + size_t(ROWS)*TAKEN*WIDTH*2, sums = factor + 256;
    e.step("draft.fuse.inputs", "dt_inputs", {p.taken[0], p.taken[1], p.taken[2], p.taken[3], p.taken[4], text, factor, sums}, groups(rows), COLUMNS);
    e.wait();
    e.step("draft.fuse", "mu_fuse", {end["fc"].data, text, factor, sums, p.sum}, groups(WIDTH/16), EIGHT, To{WIDTH, WIDTH});
    e.wait();
    e.step("draft.fuse.norm", "draft_norm", {p.sum, end["enc.output_norm"].data, p.input}, groups(rows), COLUMNS);
    if (!p.input16.buffer) return;
    e.wait();
    e.step("draft.fuse.half", "muse_plain_half", {p.input, p.input16, p.factor, p.sums}, groups(rows, WIDTH/256), LANES);
}), 1e-2});

const Register keys({"draft.keys", "draft.keys.tiles", false, 1, ROWS, true, {{"attn_k", Q4}, {"attn_v", Q4}}, {"mu_query", "draft_fresh"}, matrices, steps([](Encoder & e, const Layer & l, const Places & p, int) {
    constexpr int FEW = SHARED*HEAD;
    e.step("draft.keys.k", "mu_query", {l["attn_k"].data, p.input16, p.factor, p.sums, p.scratch}, groups(FEW/16), EIGHT, To{FEW, 2*FEW});
    e.step("draft.keys.v", "mu_query", {l["attn_v"].data, p.input16, p.factor, p.sums, p.scratch + FEW*4}, groups(FEW/16), EIGHT, To{FEW, 2*FEW});
    e.wait();
    const auto layer = uint32_t(l.number);
    for (int i = 0; i < p.chats; ++i) {
        const size_t row = size_t(p.guests[i].row);
        e.chat(i);
        e.step("draft.keys.fresh", "draft_fresh", {p.scratch + row*2*FEW*4, l["attn_k_norm"].data, p.lines + row*sizeof(Line), p.fresh + row*HEAD*2}, groups(2*SHARED, p.guests[i].rows), LANES, layer);
    }
    e.chat(-1);
}), 1e-2});

const Register join({"draft.join", "draft.join.tiles", false, 1, ROWS, false, {{"attn_conv_proj", MIX}, {"ffn_conv_proj", MIX}}, {"draft_join", "dt_mix", "dt_conv", "draft_conv"},
    [](const Chip & c, const core::Layer & l) { return c.matrices && l.weights.count("attn_conv_proj"); }, steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    const uint32_t owes = p.join != Places::FIRST;
    const Span mix = p.mix + size_t(p.turn)*PLACES*4*GROUPS*4, old = p.mix + size_t(1 - p.turn)*PLACES*4*GROUPS*4, normed = p.scratch;
    const Span base = owes ? (*p.before)[p.second ? "attn_conv_base" : "ffn_conv_base"].data : p.stream, own = l[p.second ? "ffn_conv_base" : "attn_conv_base"].data;
    e.step("draft.join", "draft_join", {p.stream, owes ? p.owed : p.stream, old, base, p.norm, p.added, normed}, groups(rows), COLUMNS, owes);
    e.wait();
    e.step("draft.join.mix", "dt_mix", {l[p.second ? "ffn_conv_proj" : "attn_conv_proj"].data, normed, mix}, groups(4*GROUPS/16), COLUMNS);
    e.wait();
    if (p.input16.buffer) e.step("draft.join.conv", "dt_conv", {normed, mix, own, p.input, p.input16, p.factor, p.sums}, groups(rows), COLUMNS);
    else e.step("draft.join.conv", "draft_conv", {normed, mix, own, p.input}, groups(rows), COLUMNS);
}), 1e-2});

const Register attention({"draft.attention", "draft.attention.tiles", false, 1, ROWS, true, {{"attn_q", Q4}, {"attn_k", Q4}, {"attn_v", Q4}, {"attn_output", Q4}}, {"mu_query", "mu_output", "dt_ready", "dt_look"}, matrices,
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
    constexpr int ALL = HEADS*HEAD, FEW = SHARED*HEAD;
    const Span q = p.scratch, k = q + PLACES*ALL*4, v = k + PLACES*FEW*4, own = v + PLACES*FEW*4, out = own + size_t(HEADS + 2*SHARED)*16*HEAD*2, factor = out + PLACES*ALL*2, sums = factor + 256;
    const int layer = l.number;
    e.step("draft.attention.k", "mu_query", {l["attn_k"].data, p.input16, p.factor, p.sums, k}, groups(FEW/16), EIGHT, To{FEW, FEW});
    e.step("draft.attention.v", "mu_query", {l["attn_v"].data, p.input16, p.factor, p.sums, v}, groups(FEW/16), EIGHT, To{FEW, FEW});
    e.step("draft.attention.q", "mu_query", {l["attn_q"].data, p.input16, p.factor, p.sums, q}, groups(ALL/16), EIGHT, To{ALL, ALL});
    e.wait();
    e.step("draft.attention.ready", "dt_ready", {q, k, v, l["attn_q_norm"].data, l["attn_k_norm"].data, own}, groups(HEADS + 2*SHARED, rows), LANES);
    e.wait();
    e.step("draft.attention.look", "dt_look", {own, p.table[p.chat], out, factor, sums}, groups(HEADS/2, rows > 8 ? 2 : 1), EIGHT, layer);
    e.wait();
    e.step("draft.attention.out", "mu_output", {l["attn_output"].data, out, factor, sums, p.owed}, groups(WIDTH/16), EIGHT, To{WIDTH, WIDTH});
}), 1e-2});

}  // namespace
}  // namespace muse_draft
