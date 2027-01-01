// The ways of Qwen4's attention: 4 waves with three waits, see attention.metal.
#include "../qwen4.h"
#include "../plain.h"
#include <cstring>

namespace qwen4 { namespace {
using namespace core;

// A check of guesses that are a tree goes the plain way
const Way & plain() {
    for (const auto & w : ways()) if (!strcmp(w.name, "qwen4.attention.plain")) return w;
    throw std::runtime_error("no plain attention");
}
struct Shape { int look = 4, quads = 2, choose = 16; };        // SIMD groups of a thread group, and groups of 4 tokens that one looks at at once

Way attention(const char * name, Shape shape) {
    const std::string look = "attention_look_" + std::to_string(shape.look) + "_" + std::to_string(shape.quads);
    return {"qwen4.attention", name, false, 1, ROWS, false, {}, {"attention_query", "attention_shared", "attention_small", "attention_store", "attention_groups", "attention_choose", look, "attention_output"},
        [](const Chip & c, const core::Layer & l) {
            for (const char * w : {"attn_q", "attn_k", "attn_v", "attn_output"}) if (l[w].type != "Q8_0") return false;
            return c.matrices && l["indexer.k_proj"].type == "BF16" && l["indexer.q_proj"].type == "BF16";
        },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            int most = 0;
            for (int i = 0; i < p.chats; ++i) {
                if (p.guests[i].tree) return plain().encode(e, l, p, rows);
                most = std::max(most, p.guests[i].tokens/FOUR);
            }
            const bool chooses = most > TOP;
            constexpr int ONE = SHARED*WIDE, TWO = QUERIES*2*WIDE, FEW = SCOUTS*HEAD, LIST = TOP + 32;
            constexpr size_t F = 4;
            Pieces piece{p.scratch};
            const Span q = piece(rows*TWO), k = piece(rows*ONE), v = piece(rows*ONE), index = piece(rows*HEAD), out = piece(rows*QUERIES*WIDE), scout = piece(chooses ? rows*FEW : 1), list = piece(chooses ? rows*LIST : 1);
            const Span scores = piece(chooses ? int64_t(rows)*most : 1);
            if (scores.at + size_t(rows)*size_t(most)*F > p.scratch.at + core::Places::SCRATCH) return plain().encode(e, l, p, rows);
            const int sets = (rows + 7)/8;
            struct Small { uint32_t outputs; };
            struct Share { uint32_t at, groups; };
            const auto lanes = [](int simds) { return MTLSizeMake(size_t(simds)*32, 1, 1); };
            e.step("attention.q", "attention_query", {l["attn_q"].data, p.input, q}, groups(TWO/16, sets), lanes(8));
            e.step("attention.k", "attention_shared", {l["attn_k"].data, p.input, k}, groups(ONE/16, sets), lanes(8));
            e.step("attention.v", "attention_shared", {l["attn_v"].data, p.input, v}, groups(ONE/16, sets), lanes(8));
            e.step("attention.index", "attention_small", {l["indexer.k_proj"].data, p.input, index}, groups(HEAD/8), lanes(8), Small{HEAD});
            if (chooses) e.step("attention.scout", "attention_small", {l["indexer.q_proj"].data, p.input, scout}, groups(FEW/8), lanes(8), Small{FEW});
            e.wait();
            const auto at = [&](const Guest & g, Span s, int width) { return s + size_t(g.row)*size_t(width)*F; };
            const auto share = [&](const Keep & keep, const Guest & g) { return Share{keep.at, g.tokens/FOUR > TOP ? uint32_t(most) : 0}; };
            each(e, p, [&](const Keep & keep, const Guest & g, Span) {
                e.step("attention.store", "attention_store", {at(g, k, ONE), at(g, v, ONE), at(g, index, HEAD), l["attn_k_norm"].data, keep.table}, groups(SHARED, g.rows), LANES, share(keep, g));
                e.step("attention.groups", "attention_groups", {at(g, index, HEAD), l["indexer.k_norm"].data, keep.table}, groups((ROWS + g.rows)/FOUR + 2), LANES, share(keep, g));
                if (g.tokens/FOUR > TOP) e.step("attention.choose", "attention_choose", {at(g, scout, FEW), l["indexer.q_norm"].data, l["indexer.k_norm"].data, at(g, index, HEAD), keep.table, at(g, scores, most), at(g, list, LIST)},
                    groups(g.rows), lanes(shape.choose), share(keep, g));
            });
            e.wait();
            each(e, p, [&](const Keep & keep, const Guest & g, Span) {
                e.step("attention.look", look.c_str(), {at(g, q, TWO), l["attn_q_norm"].data, keep.table, at(g, list, LIST), at(g, out, QUERIES*WIDE)}, groups(QUERIES, g.rows), lanes(shape.look), share(keep, g));
            });
            e.wait();
            e.step("attention.output", "attention_output", {l["attn_output"].data, out, p.owed}, groups(WIDTH/8, sets), lanes(16));
        }), 1e-4};
}
// On the M4 Max this shape is the fastest one for 8 rows behind 2,240 and 8,000 tokens (313 and 359 us a layer, others 317 to 347 and 374 to 415), and within 5 us of the best at 4 rows behind 300. One shape for all numbers of rows,
// so that they add in the same order
const Register tiles(attention("qwen4.attention.tiles", {4, 2}));
#ifdef QWEN4_ATTENTION_ALL
const Register a(attention("qwen4.attention.a", {8, 1})), b(attention("qwen4.attention.b", {8, 2})), c(attention("qwen4.attention.c", {4, 2})), d(attention("qwen4.attention.d", {16, 2})), f(attention("qwen4.attention.f", {4, 4, 8})),
    g(attention("qwen4.attention.g", {8, 4, 32}));
#endif
} }
