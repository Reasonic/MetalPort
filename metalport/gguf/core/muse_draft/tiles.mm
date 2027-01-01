// Muse's draft on fast chips: the steps of tiles.metal (SIMD matrices) and unit.metal (matrix unit, M5), and the orders of the convolutions' weights.
//
// Rounded: the inputs of the large products, queries, keys and attention's result to FP16. The largest numbers are far inside FP16, as in the target.
// The softmax has no maximum: queries and keys have the length sqrt(128) times their norm's weights, so a score is at most sqrt(128)*(largest weight of q)*(of k).
// Calculated from the file of Muse Glimmer 1.5 30B's draft that is 42.3 in all layers, and exp stays inside FP32 up to 88.
#include "../muse_draft.h"
#include "../plain.h"
#include <array>
#include <cstring>
#include <deque>
#include <dispatch/dispatch.h>

namespace muse_draft {
namespace {

using namespace core;
// What differs between the two kinds of chip: the products and the orders of their weights. The ways are tried in this order, so a chip with the unit takes the second kind only
// if a kernel of the first did not compile. mu_unit_product is the target's (muse/attention_unit.metal).
struct Kind { const char * end, * q4, * mix; std::vector<std::string> products; const char * mixer; bool unit; };
const Kind UNIT = {".unit", "q4.rows32", "bf16.rows32", {"mu_unit_product"}, "du_mix", true}, TILES = {".tiles", "q4.tiles16", "bf16.tiles16", {"mu_query", "mu_output", "mu_fuse"}, "dt_mix", false};
const char * name(const char * part, const Kind & k) { static std::deque<std::string> all; return all.emplace_back(std::string(part) + k.end).c_str(); }
std::vector<std::string> with(std::vector<std::string> own, const Kind & k) { own.insert(own.end(), k.products.begin(), k.products.end()); return own; }
// out[row][0 to outputs] of rows that are `to` values long
void product(Encoder & e, const Kind & k, const char * step, const char * tiles, const core::Tensor & w, Span text, Span factor, Span sums, Span out, int to) {
    const int inputs = int(w.ne[0]), outputs = int(w.ne[1]);
    if (k.unit) e.step(step, "mu_unit_product", {w.data, text, factor, out}, groups(outputs/32), {256, 1, 1}, std::array<int, 3>{inputs, outputs, to});
    else e.step(step, tiles, {w.data, text, factor, sums, out}, groups(outputs/16), {256, 1, 1}, std::array<int, 2>{outputs, to});
}
constexpr MTLSize EIGHT = {256, 1, 1}, COLUMNS = {GROUPS, 1, 1};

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
// bf16.rows32: blocks of 32 outputs x 64 inputs, output by output. Blocks go along the inputs first.
template<bool BACK> void blocks(const Tensor & t, const uint8_t * from, uint8_t * to) {
    const size_t inputs = size_t(t.ne[0]), along = inputs/64;
    dispatch_apply(size_t(t.ne[1]), DISPATCH_APPLY_AUTO, ^(size_t o) {
        for (size_t b = 0; b < along; ++b) { const size_t block = ((o/32*along + b)*32 + o%32)*128, file = (o*inputs + b*64)*2; if (BACK) memcpy(to + file, from + block, 128); else memcpy(to + block, from + file, 128); }
    });
}
using Move = void (*)(const Tensor &, const uint8_t *, uint8_t *);
Order order(const char * name, Move make, Move back) {
    return {name, [](const Tensor & t) { return size_t(t.ne[0]*t.ne[1])*2; }, [=](const Chip &, const Tensor & t, const uint8_t * file, uint8_t * to) { make(t, file, to); }, [=](const Chip &, const Tensor & t, const uint8_t * from, uint8_t * file) { back(t, from, file); },
        [](const Tensor & t, const uint8_t *) { return t.type == "BF16" && t.ne[0] == WIDTH && t.ne[1] == 4*GROUPS && t.ne[2] == 1; }};
}
const bool added = (orders().push_back(order(TILES.mix, tiles<false>, tiles<true>)), orders().push_back(order(UNIT.mix, blocks<false>, blocks<true>)), true);

bool chip_has(const Chip & c, const Kind & k) { return k.unit ? c.unit : c.matrices; }

Way fuse(const Kind & k) { return {"draft.fuse", name("draft.fuse", k), false, 1, ROWS, false, {{"fc", k.q4}}, with({"dt_inputs", "draft_norm", "muse_plain_half"}, k), [&k](const Chip & c, const core::Layer &) { return chip_has(c, k); }, steps([&k](Encoder & e, const Layer & end, const Places & p, int rows) {
    const Span text = p.scratch, factor = text + size_t(ROWS)*TAKEN*WIDTH*2, sums = factor + 256;
    e.step("draft.fuse.inputs", "dt_inputs", {p.taken[0], p.taken[1], p.taken[2], p.taken[3], p.taken[4], text, factor, sums}, groups(rows), COLUMNS);
    e.wait();
    product(e, k, "draft.fuse", "mu_fuse", end["fc"], text, factor, sums, p.sum, WIDTH);
    e.wait();
    e.step("draft.fuse.norm", "draft_norm", {p.sum, end["enc.output_norm"].data, p.input}, groups(rows), COLUMNS);
    if (!p.input16.buffer) return;
    e.wait();
    e.step("draft.fuse.half", "muse_plain_half", {p.input, p.input16, p.factor, p.sums}, groups(rows, WIDTH/256), LANES);
}), 1e-2}; }

Way keys(const Kind & k) { return {"draft.keys", name("draft.keys", k), false, 1, ROWS, true, {{"attn_k", k.q4}, {"attn_v", k.q4}}, with({"draft_fresh"}, k), [&k](const Chip & c, const core::Layer &) { return chip_has(c, k); }, steps([&k](Encoder & e, const Layer & l, const Places & p, int) {
    constexpr int FEW = SHARED*HEAD;
    product(e, k, "draft.keys.k", "mu_query", l["attn_k"], p.input16, p.factor, p.sums, p.scratch, 2*FEW);
    product(e, k, "draft.keys.v", "mu_query", l["attn_v"], p.input16, p.factor, p.sums, p.scratch + FEW*4, 2*FEW);
    e.wait();
    const auto layer = uint32_t(l.number);
    for (int i = 0; i < p.chats; ++i) {
        const size_t row = size_t(p.guests[i].row);
        e.chat(i);
        e.step("draft.keys.fresh", "draft_fresh", {p.scratch + row*2*FEW*4, l["attn_k_norm"].data, p.lines + row*sizeof(Line), p.fresh + row*HEAD*2}, groups(2*SHARED, p.guests[i].rows), LANES, layer);
    }
    e.chat(-1);
}), 1e-2}; }

Way join(const Kind & k) { return {"draft.join", name("draft.join", k), false, 1, ROWS, false, {{"attn_conv_proj", k.mix}, {"ffn_conv_proj", k.mix}}, {"draft_join", k.mixer, "dt_conv", "draft_conv"},
    [&k](const Chip & c, const core::Layer & l) { return chip_has(c, k) && l.weights.count("attn_conv_proj"); }, steps([&k](Encoder & e, const Layer & l, const Places & p, int rows) {
    const uint32_t owes = p.join != Places::FIRST;
    const Span mix = p.mix + size_t(p.turn)*PLACES*4*GROUPS*4, old = p.mix + size_t(1 - p.turn)*PLACES*4*GROUPS*4, normed = p.scratch;
    const Span base = owes ? (*p.before)[p.second ? "attn_conv_base" : "ffn_conv_base"].data : p.stream, own = l[p.second ? "ffn_conv_base" : "attn_conv_base"].data;
    e.step("draft.join", "draft_join", {p.stream, owes ? p.owed : p.stream, old, base, p.norm, p.added, normed}, groups(rows), COLUMNS, owes);
    e.wait();
    e.step("draft.join.mix", k.mixer, {l[p.second ? "ffn_conv_proj" : "attn_conv_proj"].data, normed, mix}, groups(4*GROUPS/(k.unit ? 32 : 16)), k.unit ? EIGHT : COLUMNS);
    e.wait();
    if (p.input16.buffer) e.step("draft.join.conv", "dt_conv", {normed, mix, own, p.input, p.input16, p.factor, p.sums}, groups(rows), COLUMNS);
    else e.step("draft.join.conv", "draft_conv", {normed, mix, own, p.input}, groups(rows), COLUMNS);
}), 1e-2}; }

Way attention(const Kind & k) { return {"draft.attention", name("draft.attention", k), false, 1, ROWS, true, {{"attn_q", k.q4}, {"attn_k", k.q4}, {"attn_v", k.q4}, {"attn_output", k.q4}}, with({"dt_ready", "dt_look"}, k), [&k](const Chip & c, const core::Layer &) { return chip_has(c, k); },
    steps([&k](Encoder & e, const Layer & l, const Places & p, int rows) {
    constexpr int ALL = HEADS*HEAD, FEW = SHARED*HEAD;
    const Span q = p.scratch, key = q + PLACES*ALL*4, v = key + PLACES*FEW*4, own = v + PLACES*FEW*4, out = own + size_t(HEADS + 2*SHARED)*16*HEAD*2, factor = out + PLACES*ALL*2, sums = factor + 256;
    const int layer = l.number;
    product(e, k, "draft.attention.k", "mu_query", l["attn_k"], p.input16, p.factor, p.sums, key, FEW);
    product(e, k, "draft.attention.v", "mu_query", l["attn_v"], p.input16, p.factor, p.sums, v, FEW);
    product(e, k, "draft.attention.q", "mu_query", l["attn_q"], p.input16, p.factor, p.sums, q, ALL);
    e.wait();
    e.step("draft.attention.ready", "dt_ready", {q, key, v, l["attn_q_norm"].data, l["attn_k_norm"].data, own, sums}, groups(HEADS + 2*SHARED, rows), LANES);
    e.wait();
    e.step("draft.attention.look", "dt_look", {own, p.table[p.chat], out, factor, sums}, groups(HEADS, rows > 8 ? 2 : 1), EIGHT, layer);
    e.wait();
    product(e, k, "draft.attention.out", "mu_output", l["attn_output"], out, factor, sums, p.owed, WIDTH);
}), 1e-2}; }

const bool ready = [] { for (const Kind * k : {&UNIT, &TILES}) for (auto make : {fuse, keys, join, attention}) Register(make(*k)); return true; }();

}  // namespace
}  // namespace muse_draft
