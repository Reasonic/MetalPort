// Muse's feed-forward and its output table on chips with a matrix unit (M5): checks of 1 to 16 rows, and the feed-forward of a prompt's pieces.
// The kernels are in unit.metal.
// Rounded: the inputs to FP16 by the join, silu(gate)*up to FP16, and a weight to FP16 when it is opened. Nothing else.
#include "../muse.h"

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
// Pieces of a prompt: thread groups of 32 rows, and of 16 for the last 1 to 16. Made for 17 to 32 rows, a question in a chat that is kept: there gate or up takes 0.56 ms
// instead of 0.98 with the check's kernel twice, and down 0.62 instead of 1.03 (M5, each product alone, 28 rows, 1 January 2027). From about 41 rows on INT8 is faster.
const Register feed_rows{{
    "muse.feed", "muse.feed.unit.rows", /*exact*/ false, ROWS + 1, PIECE, /*input16*/ true,
    {{"ffn_gate", ORDER}, {"ffn_up", ORDER}, {"ffn_down", ORDER}},
    {"muse_unit_rows_open_16", "muse_unit_rows_open_32", "muse_unit_rows_down_16", "muse_unit_rows_down_32"},
    [](const Chip & c, const Layer & l) { return c.unit && large(l, "ffn_gate") && large(l, "ffn_up") && large(l, "ffn_down"); },
    muse::steps([](Encoder & e, const muse::Layer & l, const muse::Places & p, int rows) {
        const int whole = (rows + 15)/32, tail = rows > whole*32;          // pieces of 32 rows, and one of 16
        auto each = [&](auto step) { if (whole) step("32", size_t(0), whole, 128); if (tail) step("16", size_t(whole)*32, 1, 256); };
        each([&](const char * size, size_t r, int pieces, int lanes) {
            e.step("feed.open", (std::string("muse_unit_rows_open_") + size).c_str(), {l["ffn_gate"].data, l["ffn_up"].data, p.input16 + r*muse::WIDTH*2, p.factor + r*4, p.scratch + r*muse::INNER*2},
                MTLSizeMake(muse::INNER/32, size_t(pieces), 1), MTLSizeMake(size_t(lanes), 1, 1)); });
        e.wait();
        each([&](const char * size, size_t r, int pieces, int lanes) {
            e.step("feed.down", (std::string("muse_unit_rows_down_") + size).c_str(), {l["ffn_down"].data, p.scratch + r*muse::INNER*2, p.owed + r*muse::WIDTH*4},
                MTLSizeMake(muse::WIDTH/32, size_t(pieces), 1), MTLSizeMake(size_t(lanes), 1, 1)); });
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
