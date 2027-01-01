// The draft's 16 best words of each place without reading the whole output table, 693 MB in the file. A small copy of it finds a few hundred words, and only these get their
// exact scores from the whole table. So a score is right, but a word can be missed.
//
// The draft's file has two more tensors then, from validation/gguf/core/make_small_table.py:
//   small_asks    F16  [6656, numbers]       the directions in which the small copy is kept: z = asks*input
//   small_table   Q4_K [columns, 202048]     about the output table in these directions. The first 128 numbers have 8 bits, as two columns each, the others 4. So
//                                            columns = numbers + 128
// Without them the plain way is used. Nothing here can change an answer, only how many guesses are right.
// The step draft.words, 1 January 2027, M4 Max: 8 rows 0.69 ms instead of 1.99, 16 rows 1.10 instead of 3.75. M5: 8 rows 1.41 instead of 5.25, 16 rows 1.66 instead of 5.24.
#include "../engine.h"
#include "../muse_draft.h"
#include "../plain.h"

namespace muse_draft {
namespace {

using namespace core;
struct Small { int32_t columns, numbers, eight, words, room; };
constexpr int EIGHT = 128, WORDS = 256, ROOM = 2*WORDS;             // exact scores for at least WORDS words of each place. More than ROOM can't be kept

bool fits(const core::Layer & l) {
    if (!l.weights.count("small_table") || !l.weights.count("small_asks")) return false;
    const auto & t = l["small_table"], & a = l["small_asks"];
    return t.type == "Q4_K" && t.ne[0]%256 == 0 && t.ne[1] == TOKENS && a.type == "F16" && a.ne[0] == WIDTH && a.ne[1] == t.ne[0] - EIGHT && t.ne[0] <= 2048;
}
void words(Encoder & e, const Layer & end, const Places & p, int rows, bool unit) {
    const auto & table = end["small_table"], & asks = end["small_asks"], & whole = (*p.table_layer)["output"];
    need(whole.order == (unit ? "q4.rows32" : "q4.tiles16"), "draft.words.small wants the target's output table in another order");
    const Small a = {int32_t(table.ne[0]), int32_t(asks.ne[1]), EIGHT, WORDS, ROOM};
    const Span z = p.scratch, columns = z + size_t(PLACES*a.numbers)*4, sums = columns + size_t(PLACES*a.columns)*2, list = sums + size_t(PLACES*a.columns/256)*4, exact = list + size_t(PLACES*ROOM)*4;
    const MTLSize each = groups(rows), eight = MTLSizeMake(256, 1, 1), many = MTLSizeMake(1024, 1, 1);
    e.step("draft.words.ask", "small_ask", {asks.data, p.input16, z}, groups((a.numbers + 7)/8), eight, a);
    e.wait();
    e.step("draft.words.columns", "small_columns", {z, columns, sums}, each, LANES, a);
    e.wait();
    if (unit) e.step("draft.words.score", "small_score_unit", {table.data, columns, p.scores}, groups((TOKENS/32 + 7)/8), eight, a);
    else e.step("draft.words.score", rows > 8 ? "small_score_16" : "small_score_8", {table.data, columns, sums, p.scores}, groups((TOKENS/16 + 3)/4), MTLSizeMake(128, 1, 1), a);
    e.wait();
    e.step("draft.words.pick", "small_pick", {p.scores, list}, each, many, a);
    e.wait();
    if (unit) e.step("draft.words.exact", "small_exact_unit", {whole.data, p.input16, p.factor, p.sums, list, exact}, groups(ROOM/256, rows), eight, a);
    else e.step("draft.words.exact", "small_exact", {whole.data, p.input16, p.factor, p.sums, list, exact}, groups(ROOM/8, rows), eight, a);
    e.wait();
    e.step("draft.words.best", "small_best", {list, exact, p.ids, p.unary}, each, MTLSizeMake(ROOM, 1, 1), a);
}
const Register tiles({"draft.words", "draft.words.small", false, 1, PLACES, /*input16*/ true, {{"small_table", "q4.tiles16.oneway"}}, {"small_ask", "small_columns", "small_score_8", "small_score_16", "small_pick", "small_exact", "small_best"},
    [](const Chip & c, const core::Layer & l) { return c.matrices && !c.unit && fits(l); },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) { words(e, l, p, rows, false); }), 1e-3});
const Register unit({"draft.words", "draft.words.small.unit", false, 1, PLACES, /*input16*/ true, {{"small_table", "q4.rows32"}}, {"small_ask", "small_columns", "small_score_unit", "small_pick", "small_exact_unit", "small_best"},
    [](const Chip & c, const core::Layer & l) { return c.unit && fits(l); },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) { words(e, l, p, rows, true); }), 1e-3});

}  // namespace
}  // namespace muse_draft
