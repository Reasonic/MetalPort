// Muse's attention and join in the own engine: the steps and the Register lines for attention.metal and attention_unit.metal.
#include "unit8.h"
#include <algorithm>
#include <memory>
namespace muse { namespace {
using namespace core;

constexpr int ALL = HEADS*HEAD, FEW = SHARED*HEAD;
#ifdef GAP_TEST
int KEYS = 24, LOOK = 0, CUT = 0;        // LOOK 1: by hand, 2: the unit, 3: the unit with weights in FP32. CUT: parts of the text, WIDE: SIMD groups, COPY: they share a copy
int WIDE = 0; bool COPY = false;
#else
constexpr int LOOK = 0, CUT = 0, WIDE = 0; constexpr bool COPY = false;
constexpr int KEYS = 24;        // SIMD groups for a head of keys: 8, 16 or 24. M4 Max, all four products of a layer: 87, 85, 83 us at 1 row, 102, 99, 93 at 8, 183, 183, 173 at 16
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
// Pieces of a prompt, always chains. Products in FP16 wait in places of their own, then keys and values are stored, then every row looks.
// M4 Max, 1 January 2027, a layer: 256 rows after 2,000 tokens 4.5 ms against 5.4 in checks of 16, 64 rows 1.21 against 1.37. Only 17 rows over 8,000 tokens in a layer without a window are slower (0.83 against 0.69).
// unit: the products on the matrix unit, 1: in FP16, 32 rows at a time and 16 for the rest, 2: in INT8, all rows at once. The rest is the same there.
Way pieces(int unit = 0) {
    const char * q4 = unit ? "q4.rows32" : "q4.tiles16"; std::vector<std::string> kernels = {"mu_prompt_store", "mu_prompt_attend", "mu_prompt_attend_copy", "mu_prompt_gate_sums"};
    if (unit) kernels.push_back("mu_unit_prompt_attend");
    if (unit == 2) for (const auto & n : kernels8({"muse_eight_half_", "muse_eight_float_"})) kernels.push_back(n);
    else if (unit) for (const char * n : {"mu_unit_rows_half_16", "mu_unit_rows_half_32", "mu_unit_rows_float_16", "mu_unit_rows_float_32"}) kernels.push_back(n);
    else for (const char * n : {"mu_prompt_query_", "mu_prompt_output_"}) for (int i = 1; i <= 4; ++i) kernels.push_back(n + std::to_string(i));
    return {"muse.attention", unit == 2 ? "muse.attention.unit.int8" : unit ? "muse.attention.unit.pieces" : "muse.attention.pieces", false, unit == 2 ? EIGHT : ROWS + 1, PIECE, true, {{"attn_q", q4}, {"attn_gate", q4}, {"attn_k", q4}, {"attn_v", q4}, {"attn_output", q4}}, kernels,
        [unit](const Chip & c, const core::Layer &) { return c.matrices && c.unit == (unit > 0); },
        steps([unit](Encoder & e, const Layer & l, const Places & p, int rows) {
            int stored = 0; for (int i = 0; i < p.chats; ++i) stored = std::max(stored, p.guests[i].tokens - p.guests[i].rows);
            const int parts = CUT ? CUT : stored < 1000 ? 1 : 4, width = WIDE ? WIDE : unit ? 1 : 8; const bool copy = COPY;          // one run on an M4 Max: within 1% of the best at 32, 64, 128 and 256 rows after 0, 2,000 and 8,000 tokens; the border of 1,000 is a guess
            const size_t room = size_t(rows + 31)/32*32; Span at = p.scratch; auto place = [&](size_t values, size_t bytes) { const Span s = at; at = at + (room*values*bytes + 255)/256*256; return s; };
            const Span q = place(ALL, 2), gate = place(ALL, 2), k = place(FEW, 2), v = place(FEW, 2), mid = place(ALL, 2), factor = place(1, 4), sums = place(ALL/256, 4), ends = place(size_t(HEADS)*parts, 4), out = place(size_t(ALL)*parts, 2);        // 15 MB with 4 parts, and 4 MB for INT8 inputs
            std::unique_ptr<Inputs8> text, looked; if (unit == 2) { text = std::make_unique<Inputs8>(at, WIDTH, 64, PIECE, true); looked = std::make_unique<Inputs8>(at, ALL, 64, PIECE, true); text->make(e, p.input16, p.factor, rows, true); e.wait(); }
            auto product = [&](const char * name, const std::string & kernel, const char * weights, Span x, Span f, Span s, int inputs, Span to, int outputs, size_t bytes) {        // whole tiles of 32 rows, then one of 8 to 32 for the rest
                if (unit == 2) return (inputs == WIDTH ? text : looked)->product(e, name, bytes == 2 ? "muse_eight_half_" : "muse_eight_float_", l[weights].data, to, outputs, rows);
                if (unit) { struct { int inputs, outputs, to; } o = {inputs, outputs, outputs}; const int n = (rows + 15)/32;
                    auto some = [&](const char * each, int r, int count) { if (count) e.step(name, (std::string(bytes == 2 ? "mu_unit_rows_half_" : "mu_unit_rows_float_") + each).c_str(), {l[weights].data, x + size_t(r)*inputs*2, f + size_t(r)*4, to + size_t(r)*outputs*bytes}, MTLSizeMake(size_t(outputs)/32, size_t(count), 1), MTLSizeMake(256, 1, 1), o); };
                    some("32", 0, n); some("16", n*32, rows > n*32); return; }
                struct { int outputs, to; } size = {outputs, outputs}; const int whole = rows/32*32;
                auto some = [&](int r, int n) { if (!n) return; const int sets = std::min((n + 7)/8, 4);
                    e.step(name, (kernel + std::to_string(sets)).c_str(), {l[weights].data, x + size_t(r)*inputs*2, f + size_t(r)*4, s + size_t(r)*(inputs/256)*4, to + size_t(r)*outputs*bytes}, MTLSizeMake(size_t(outputs)/16, size_t(n + sets*8 - 1)/(sets*8), 1), MTLSizeMake(256, 1, 1), size); };
                some(0, whole); some(whole, rows - whole); };
            auto each = [&](auto f) { for (int i = 0; i < p.chats; ++i) { e.chat(i); f(i, size_t(p.guests[i].row)); } e.chat(-1); }; struct Share { int at, window; };
            product("attention.k", "mu_prompt_query_", "attn_k", p.input16, p.factor, p.sums, WIDTH, k, FEW, 2); product("attention.v", "mu_prompt_query_", "attn_v", p.input16, p.factor, p.sums, WIDTH, v, FEW, 2);
            product("attention.q", "mu_prompt_query_", "attn_q", p.input16, p.factor, p.sums, WIDTH, q, ALL, 2); product("attention.gate", "mu_prompt_query_", "attn_gate", p.input16, p.factor, p.sums, WIDTH, gate, ALL, 2);
            e.wait();
            each([&](int i, size_t row) { e.step("attention.store", "mu_prompt_store", {k + row*FEW*2, v + row*FEW*2, l["attn_k_norm"].data, p.keep[i].table}, MTLSizeMake(p.guests[i].rows, SHARED, 1), MTLSizeMake(32, 1, 1), Share{int(p.keep[i].at/2), l.window ? WINDOW : 0}); });
            e.wait();
            each([&](int i, size_t row) { const int n = 2*p.guests[i].rows, groups = std::min(width, n); const Share share{int(p.keep[i].at/2), l.window ? WINDOW : 0};
                if (width == 1) { e.step("attention.look", "mu_unit_prompt_attend", {q + row*ALL*2, l["attn_q_norm"].data, p.lines, p.keep[i].table, out + row*ALL*parts*2, ends + row*HEADS*parts*4}, MTLSizeMake(parts, SHARED, n/2), MTLSizeMake(32, 1, 1), share); return; }      // the matrix unit
                e.step("attention.look", copy ? "mu_prompt_attend_copy" : "mu_prompt_attend", {q + row*ALL*2, l["attn_q_norm"].data, p.lines, p.keep[i].table, out + row*ALL*parts*2, ends + row*HEADS*parts*4}, MTLSizeMake(parts, SHARED, (n + groups - 1)/groups), MTLSizeMake(32*groups, 1, 1), share); });
            e.wait();
            e.step("attention.gated", "mu_prompt_gate_sums", {out, ends, gate, mid, factor, sums}, MTLSizeMake(rows, HEADS/2, 1), MTLSizeMake(64, 1, 1), parts);
            e.wait();
            if (looked) { looked->make(e, mid, factor, rows, false); e.wait(); }
            product("attention.output", "mu_prompt_output_", "attn_output", mid, factor, sums, ALL, p.owed, WIDTH, 4);
        }), 3e-3, 1 << 30, PIECE};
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
Way join() { return {"muse.join", "muse.join.one", false, 1, PIECE, false, {}, {"mu_sum", "mu_sum_half"}, [](const Chip & c, const core::Layer &) { return c.matrices; },
    steps([](Encoder & e, const Layer &, const Places & p, int rows) { const bool half = p.input16.buffer;
        e.step("join", half ? "mu_sum_half" : "mu_sum", {p.owed, p.post, p.stream, p.norm, p.added, p.input, half ? p.input16 : p.input, half ? p.factor : p.input, half ? p.sums : p.input}, rows, WIDTH/8); }), 1e-4, 1 << 30, PIECE}; }
#ifndef GAP_TEST
const Register r_attention(attention()), r_pieces(pieces()), r_unit_eight(pieces(2)), r_unit_pieces(pieces(1)), r_unit(attention_unit()), r_join(join());
#endif
} }
