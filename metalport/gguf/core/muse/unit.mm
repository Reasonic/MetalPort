// Muse's feed-forward and its output table on chips with a matrix unit (M5): checks of 1 to 16 rows, and the feed-forward of a prompt's pieces.
// The kernels are in unit.metal and unit8.metal.
// Rounded, but for INT8: the inputs to FP16 by the join, silu(gate)*up to FP16, and a weight to FP16 when it is opened. Nothing else.
#include "unit8.h"

namespace {

using namespace core;
constexpr const char * ORDER = "q4.rows32";
bool large(const Layer & l, const char * name) { return l[name].type == "Q4_K"; }

const Register feed{{
    "muse.feed", "muse.feed.unit", /*exact*/ false, 1, ROWS, /*input16*/ true,
    {{"ffn_gate", ORDER}, {"ffn_up", ORDER}, {"ffn_down", ORDER}},
    {"muse_unit_open", "muse_unit_down"},
    [](const Chip & c, const Layer & l) { return c.unit && large(l, "ffn_gate") && large(l, "ffn_up") && large(l, "ffn_down"); },
    muse::steps([](Encoder & e, const muse::Layer & l, const muse::Places & p, int) {
        e.step("feed.open", "muse_unit_open", {l["ffn_gate"].data, l["ffn_up"].data, p.input16, p.factor, p.scratch}, muse::INNER/32, 256);
        e.wait();
        e.step("feed.down", "muse_unit_down", {l["ffn_down"].data, p.scratch, p.owed}, muse::WIDTH/32, 256);
    }),
    /*error*/ 3e-3,
}};
// Pieces of a prompt from 33 rows on, in INT8 (unit8.metal). Rounded: weights and inputs to INT8, but for the columns with the largest inputs, which stay in FP16: 64 for
// gate and up, and for down 128 for each 128 rows, or for all of them in the way `.one`. In front of the next one, which could do them too.
Way eight(const char * name, int group) {
    return {"muse.feed", name, /*exact*/ false, muse::EIGHT, PIECE, /*input16*/ true, {{"ffn_gate", ORDER}, {"ffn_up", ORDER}, {"ffn_down", ORDER}}, muse::kernels8({"muse_eight_open_", "muse_eight_down_"}),
        [](const Chip & c, const Layer & l) { return c.unit && l["ffn_gate"].type == "Q4_K" && l["ffn_up"].type == "Q4_K" && l["ffn_down"].type == "Q4_K"; },
        muse::steps([group](Encoder & e, const muse::Layer & l, const muse::Places & p, int rows) {
            Span at = p.scratch;
            const muse::Inputs8 in(at, muse::WIDTH, 64, PIECE, true), mid(at, muse::INNER, 128, group, false);
            const Span values = at;                 // [rows][INNER] in FP16. All places together: 19 MB
            const int open = muse::tile8(rows);
            in.make(e, p.input16, p.factor, rows, true);
            e.wait();
            e.step("feed.open", ("muse_eight_open_" + std::to_string(open)).c_str(), {l["ffn_gate"].data, l["ffn_up"].data, in.codes, in.large, in.steps, in.list, values}, MTLSizeMake(muse::INNER/32, 1, 1), muse::threads8(open), in.args);
            e.wait();
            mid.make(e, values, {}, rows, false);
            e.wait();
            mid.product(e, "feed.down", "muse_eight_down_", l["ffn_down"].data, p.owed, muse::WIDTH, rows);
        }),
        /*error*/ 2e-2, /*tokens*/ 1 << 30, /*round*/ PIECE};
}
// One list first: 180 rows take 502 ms to the first visible text instead of 555, and texts cut into pieces of 33 to 256 rows keep their perplexity: -0.06% +- 0.14 against llama.cpp,
// code, documents, German and Thai each below +1% with two errors (M5, 1 January 2027).
const Register eight_one(eight("muse.feed.unit.int8.one", PIECE)), eight_lists(eight("muse.feed.unit.int8", 128));

// The same with gate and up behind each other, and with lists for down that leave few rows of a tile empty. group 0: one list up to 128 rows, two above, each for a whole tile
Way halves(const char * name, int group) {
    return {"muse.feed", name, /*exact*/ false, muse::EIGHT, PIECE, /*input16*/ true, {{"ffn_gate", ORDER}, {"ffn_up", ORDER}, {"ffn_down", ORDER}}, muse::kernels8({"muse_eight_gate_", "muse_eight_up_", "muse_eight_down_"}),
        [](const Chip & c, const Layer & l) { return c.unit && large(l, "ffn_gate") && large(l, "ffn_up") && large(l, "ffn_down"); },
        muse::steps([group](Encoder & e, const muse::Layer & l, const muse::Places & p, int rows) {
            const int lists = group ? group : rows <= 128 ? 128 : muse::tile8((rows + 1)/2);
            Span at = p.scratch;
            const muse::Inputs8 in(at, muse::WIDTH, 64, PIECE, true), mid(at, muse::INNER, 128, lists, false);
            const Span gate = at, values = gate + size_t(PIECE)*muse::INNER*2;      // [rows][INNER] in FP16 each. All places together: 29 MB
            const int open = muse::tile8(rows); const MTLSize groups = MTLSizeMake(muse::INNER/32, 1, 1), threads = muse::threads8(open);
            in.make(e, p.input16, p.factor, rows, true);
            e.wait();
            e.step("feed.gate", ("muse_eight_gate_" + std::to_string(open)).c_str(), {l["ffn_gate"].data, in.codes, in.large, in.steps, in.list, gate, gate}, groups, threads, in.args);
            e.wait();
            e.step("feed.up", ("muse_eight_up_" + std::to_string(open)).c_str(), {l["ffn_up"].data, in.codes, in.large, in.steps, in.list, gate, values}, groups, threads, in.args);
            e.wait();
            mid.make(e, values, {}, rows, false);
            e.wait();
            mid.product(e, "feed.down", "muse_eight_down_", l["ffn_down"].data, p.owed, muse::WIDTH, rows);
        }),
        /*error*/ 2e-2, /*tokens*/ 1 << 30, /*round*/ PIECE};
}
const Register halves_lists(halves("muse.feed.unit.int8.halves", 0)), halves_one(halves("muse.feed.unit.int8.halves.one", PIECE));

// Pieces of a prompt: thread groups of 32 rows, and of 16 for the last 1 to 16. Made for 17 to 32 rows, a question in a chat that is kept: with the weights opened once a
// layer takes 1.74 ms at 28 rows instead of 3.05 with the check's kernels twice (M5, Muse's weights, same error, 1 January 2027; there gate and up ran side by side, with
// a step for silu(gate)*up behind them). From about 41 rows on INT8 is faster (the two above).
const Register feed_rows{{
    "muse.feed", "muse.feed.unit.rows", /*exact*/ false, ROWS + 1, PIECE, /*input16*/ true,
    {{"ffn_gate", ORDER}, {"ffn_up", ORDER}, {"ffn_down", ORDER}},
    {"muse_unit_rows_gate_16", "muse_unit_rows_gate_32", "muse_unit_rows_up_16", "muse_unit_rows_up_32", "muse_unit_rows_down_16", "muse_unit_rows_down_32"},
    [](const Chip & c, const Layer & l) { return c.unit && large(l, "ffn_gate") && large(l, "ffn_up") && large(l, "ffn_down"); },
    muse::steps([](Encoder & e, const muse::Layer & l, const muse::Places & p, int rows) {
        const int whole = (rows + 15)/32, tail = rows > whole*32;          // pieces of 32 rows, and one of 16
        const Span gate = p.scratch, values = gate + size_t(rows + 31)/32*32*muse::INNER*2;
        auto product = [&](const char * name, const std::string & kernel, const char * weights, Span x, int inputs, int outputs, auto... spans) {
            auto some = [&](const char * size, int r, int pieces) { if (pieces) e.step(name, (kernel + size).c_str(), {l[weights].data, x + size_t(r)*inputs*2, (spans.first + size_t(r)*spans.second)...}, MTLSizeMake(size_t(outputs)/32, size_t(pieces), 1), MTLSizeMake(256, 1, 1)); };
            some("32", 0, whole); some("16", whole*32, tail);
        };
        const std::pair factor(p.factor, size_t(4)), g(gate, size_t(muse::INNER)*2), v(values, size_t(muse::INNER)*2), owed(p.owed, size_t(muse::WIDTH)*4);
        product("feed.gate", "muse_unit_rows_gate_", "ffn_gate", p.input16, muse::WIDTH, muse::INNER, factor, g);
        e.wait();
        product("feed.up", "muse_unit_rows_up_", "ffn_up", p.input16, muse::WIDTH, muse::INNER, factor, g, v);
        e.wait();
        product("feed.down", "muse_unit_rows_down_", "ffn_down", values, muse::INNER, muse::WIDTH, owed);
    }),
    /*error*/ 3e-3, /*tokens*/ 1 << 30, /*round*/ 32,
}};
const Register table{{
    "muse.table", "muse.table.unit", /*exact*/ false, 1, ROWS, /*input16*/ true, {{"output", ORDER}}, {"muse_unit_table"},
    [](const Chip & c, const Layer & l) { return c.unit && large(l, "output"); },
    muse::steps([](Encoder & e, const muse::Layer & l, const muse::Places & p, int) {
        e.step("table", "muse_unit_table", {l["output"].data, p.input16, p.factor, p.scores}, MTLSizeMake(muse::TOKENS/32, 1, 1), MTLSizeMake(256, 1, 1), uint32_t(p.raw));
    }),
    /*error*/ 3e-3,
}};

}  // namespace
