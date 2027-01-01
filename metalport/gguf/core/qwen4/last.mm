// The ways of Qwen4's last parts, see last.metal and last_unit.metal: a mix without amounts, whose weights are all Q8_0, and the output table.
#include "../qwen4.h"
#include "../plain.h"

namespace qwen4 { namespace {
using namespace core;

const Register last({"qwen4.last", "qwen4.last.tiles", false, 1, ROWS, false, {}, {"mix_tiles_norm", "mix_tiles_down", "mix_tiles_up_q8"},
    [](const Chip & c, const core::Layer & l) { return c.matrices && std::string(l["output_hc_down"].type) == "Q8_0" && std::string(l["output_hc_up"].type) == "Q8_0"; },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        Pieces piece{p.scratch};
        const Span normed = piece(ROWS*STREAMS*WIDTH), low = piece(ROWS*LOW), nowhere = piece(ROWS*WIDTH/2);
        const int sets = (rows + 7)/8;
        struct Up { uint32_t half_too; };
        e.step("last.norm", "mix_tiles_norm", {p.streams, p.owed, p.amount, l["output_hc_norm"].data, p.added, normed}, groups(STREAMS, rows), MTLSizeMake(128, 1, 1));
        e.wait();
        e.step("last.down", "mix_tiles_down", {l["output_hc_down"].data, normed, low, p.next}, groups(LOW/8, sets), MTLSizeMake(512, 1, 1));
        e.wait();
        e.step("last.up", "mix_tiles_up_q8", {l["output_hc_up"].data, low, normed, p.input, p.input16.buffer ? p.input16 : nowhere}, groups(WIDTH/8, sets), LANES, Up{p.input16.buffer != nil});
    }), 1e-4});

// outputs of a thread group, its SIMD groups, rows of a pass
Way table(const char * name, std::string kernel, int outputs, int simds, int pass, bool unit, double error) {
    return {"qwen4.table", name, false, 1, ROWS, unit, {}, {kernel},
        [=](const Chip & c, const core::Layer & l) { return c.matrices && (!unit || c.unit) && std::string(l["output"].type) == "Q6_K"; },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            e.step("table", kernel.c_str(), {l["output"].data, unit ? p.input16 : p.input, p.scores}, groups(p.words/outputs, (rows + pass - 1)/pass), MTLSizeMake(size_t(simds)*32, 1, 1));
        }), error};
}
// The tiles come first on an M5 too: 3.05 ms against 3.25 at 8 rows, and both Macs have the same bits
const Register tiles(table("qwen4.table.tiles", "last_tiles", 16, 8, 8, false, 1e-4)), unit(table("qwen4.table.unit", "last_unit", 32, 4, ROWS, true, 2e-3));
} }
