// Muse's attention and join in the own engine: the steps and the Register lines for attention.metal and attention_unit.metal.
#include "../muse.h"
#include <algorithm>
namespace muse { namespace {
using namespace core;

constexpr int ALL = HEADS*HEAD, FEW = SHARED*HEAD;
#ifdef GAP_TEST
int KEYS = 8, LOOK = 0, CUT = 0;        // LOOK 1: by hand, 2: the unit, 3: the unit with weights in FP32. CUT: parts of the text
#else
constexpr int LOOK = 0, CUT = 0;
constexpr int KEYS = 8;         // SIMD groups for a head of keys: 8, 16 or 24
#endif
Way attention() {
    const char * q4 = "q4.tiles16";         // q4_tiles16.mm
    return {"muse.attention", "muse.attention.tiles", false, 1, ROWS, true, {{"attn_q", q4}, {"attn_gate", q4}, {"attn_k", q4}, {"attn_v", q4}, {"attn_output", q4}},
        {"mu_query", "mu_value", "mu_output", "mu_key", "mu_attend", "mu_gate"},
        [](const Chip & c, const core::Layer &) { return c.matrices && !c.unit; },
        steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
            constexpr int PARTS = 32; int tokens = 0; for (int i = 0; i < p.chats; ++i) tokens = std::max(tokens, p.guests[i].tokens);
            const int parts = rows > 8 ? 8 : rows <= 2 && tokens > 1500 ? PARTS : 16;       // measured on an M4 Max
            const Span q = p.scratch, gate = q + ROWS*ALL*4, mid = gate + ROWS*ALL*4, factor = mid + ROWS*ALL*2, sums = factor + 256, ends = sums + ROWS*ALL/256*4, out = ends + ROWS*HEADS*PARTS*4; static_assert(size_t(ROWS)*ALL*(2*4 + 2 + PARTS*2) + 256 + ROWS*ALL/256*4 + ROWS*HEADS*PARTS*4 <= core::Places::SCRATCH);
            auto each = [&](auto f) { for (int i = 0; i < p.chats; ++i) { e.chat(i); f(i, size_t(p.guests[i].row), p.lines + size_t(p.guests[i].row)*sizeof(Line)); } e.chat(-1); };
            const MTLSize eight = MTLSizeMake(256, 1, 1); auto outputs = [](int n) { return MTLSizeMake(size_t(n)/16, 1, 1); }; struct To { int outputs, to; }; struct Share { int at, window; };
            each([&](int i, size_t, Span lines) { e.step("attention.k", "mu_key", {l["attn_k"].data, p.input16, p.sums, l["attn_k_norm"].data, lines, p.keep[i].table}, MTLSizeMake(SHARED, 1, 1), MTLSizeMake(32*KEYS, 1, 1), Share{int(p.keep[i].at/2), l.window ? WINDOW : 0}); });     // first, as its groups take the longest
            e.step("attention.q", "mu_query", {l["attn_q"].data, p.input16, p.factor, p.sums, q}, outputs(ALL), eight, To{ALL, ALL});
            e.step("attention.gate", "mu_query", {l["attn_gate"].data, p.input16, p.factor, p.sums, gate}, outputs(ALL), eight, To{ALL, ALL});
            each([&](int i, size_t, Span) { e.step("attention.v", "mu_value", {l["attn_v"].data, p.input16, p.factor, p.sums, p.keep[i].table}, outputs(FEW), eight, To{FEW, int(p.keep[i].at/2)}); });
            e.wait();
            each([&](int i, size_t row, Span lines) { const int n = 2*p.guests[i].rows, width = std::min(4, n);
                e.step("attention.look", "mu_attend", {q + row*ALL*4, l["attn_q_norm"].data, lines, p.keep[i].table, out + row*ALL*parts*2, ends + row*HEADS*parts*4}, MTLSizeMake(parts, SHARED, (n + width - 1)/width), MTLSizeMake(32*width, 1, 1), Share{int(p.keep[i].at/2), l.window ? WINDOW : 0}); });
            e.wait();
            e.step("attention.gated", "mu_gate", {out, ends, gate, mid, factor, sums}, MTLSizeMake(rows, HEADS/2, 1), MTLSizeMake(64, 1, 1), parts);
            e.wait();
            e.step("attention.output", "mu_output", {l["attn_output"].data, mid, factor, sums, p.owed}, outputs(WIDTH), eight, To{WIDTH, WIDTH});
        }), 2e-3};
}
Way attention_unit() {
    const char * q4 = "q4.rows32";          // q4_rows32.mm
    return {"muse.attention", "muse.attention.unit", false, 1, ROWS, true, {{"attn_q", q4}, {"attn_gate", q4}, {"attn_k", q4}, {"attn_v", q4}, {"attn_output", q4}},
        {"mu_unit_product", "mu_unit_value", "mu_unit_key", "mu_unit_attend", "mu_attend", "mu_gate"},
        [](const Chip & c, const core::Layer &) { return c.unit; },
        steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
            int tokens = 0; for (int i = 0; i < p.chats; ++i) tokens = std::max(tokens, p.guests[i].tokens);
            const bool hand = LOOK ? LOOK == 1 : rows <= 2 || (rows <= 4 && tokens <= 2000);           // measured on an M5: with few questions a SIMD group's own 8 are faster than the unit's 16
            const int parts = CUT ? CUT : !hand ? 4 : tokens > 500 ? 16 : 8;
            const Span q = p.scratch, gate = q + ROWS*ALL*4, mid = gate + ROWS*ALL*4, factor = mid + ROWS*ALL*2, sums = factor + 256, ends = sums + ROWS*ALL/256*4, out = ends + ROWS*HEADS*32*4;          // as above
            auto each = [&](auto f) { for (int i = 0; i < p.chats; ++i) { e.chat(i); f(i, size_t(p.guests[i].row), p.lines + size_t(p.guests[i].row)*sizeof(Line)); } e.chat(-1); };
            const MTLSize eight = MTLSizeMake(256, 1, 1); auto outputs = [](int n) { return MTLSizeMake(size_t(n)/32, 1, 1); }; struct Size { int inputs, outputs, to; }; struct Share { int at, window; };
            each([&](int i, size_t, Span lines) { e.step("attention.k", "mu_unit_key", {l["attn_k"].data, p.input16, l["attn_k_norm"].data, lines, p.keep[i].table}, MTLSizeMake(SHARED, 1, 1), eight, Share{int(p.keep[i].at/2), l.window ? WINDOW : 0}); });
            e.step("attention.q", "mu_unit_product", {l["attn_q"].data, p.input16, p.factor, q}, outputs(ALL), eight, Size{WIDTH, ALL, ALL});
            e.step("attention.gate", "mu_unit_product", {l["attn_gate"].data, p.input16, p.factor, gate}, outputs(ALL), eight, Size{WIDTH, ALL, ALL});
            each([&](int i, size_t, Span) { e.step("attention.v", "mu_unit_value", {l["attn_v"].data, p.input16, p.factor, p.keep[i].table}, outputs(FEW), eight, Share{int(p.keep[i].at/2), 0}); });
            e.wait();
            each([&](int i, size_t row, Span lines) { const int n = p.guests[i].rows, width = hand ? std::min(2, 2*n) : 1;
                e.step("attention.look", hand ? "mu_attend" : LOOK == 3 ? "mu_unit_attend_32" : "mu_unit_attend", {q + row*ALL*4, l["attn_q_norm"].data, lines, p.keep[i].table, out + row*ALL*parts*2, ends + row*HEADS*parts*4}, MTLSizeMake(parts, SHARED, n), MTLSizeMake(32*width, 1, 1), Share{int(p.keep[i].at/2), l.window ? WINDOW : 0}); });
            e.wait();
            e.step("attention.gated", "mu_gate", {out, ends, gate, mid, factor, sums}, MTLSizeMake(rows, HEADS/2, 1), MTLSizeMake(64, 1, 1), parts);
            e.wait();
            e.step("attention.output", "mu_unit_product", {l["attn_output"].data, mid, factor, p.owed}, outputs(WIDTH), eight, Size{ALL, WIDTH, WIDTH});
        }), 3e-3};
}
Way join() { return {"muse.join", "muse.join.one", false, 1, ROWS, false, {}, {"mu_sum", "mu_sum_half"}, [](const Chip & c, const core::Layer &) { return c.matrices; },
    steps([](Encoder & e, const Layer &, const Places & p, int rows) { const bool half = p.input16.buffer;
        e.step("join", half ? "mu_sum_half" : "mu_sum", {p.owed, p.post, p.stream, p.norm, p.added, p.input, half ? p.input16 : p.input, half ? p.factor : p.input, half ? p.sums : p.input}, rows, WIDTH/8); }), 1e-4}; }
#ifndef GAP_TEST
const Register r_attention(attention()), r_unit(attention_unit()), r_join(join());
#endif
} }
