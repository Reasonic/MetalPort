// Muse's feed-forward and its output table on chips with a matrix unit (M5), 1 to 16 rows. The kernels are in unit.metal.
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
const Register table{{
    "muse.table", "muse.table.unit", /*exact*/ false, 1, ROWS, /*input16*/ true, {{"output", ORDER}}, {"muse_unit_table"},
    [](const Chip & c, const Layer & l) { return c.unit && large(l, "output"); },
    muse::steps([](Encoder & e, const muse::Layer & l, const muse::Places & p, int) {
        e.step("table", "muse_unit_table", {l["output"].data, p.input16, p.factor, p.scores}, MTLSizeMake(muse::TOKENS/32, 1, 1), MTLSizeMake(256, 1, 1), uint32_t(p.raw));
    }),
    /*error*/ 3e-3,
}};

}  // namespace
