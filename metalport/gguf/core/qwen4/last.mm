// The ways of Qwen4's last part: a mix without amounts, whose weights are all Q8_0, then the output table, see last.metal and last_unit.metal.
#include "../qwen4.h"
#include "../plain.h"

namespace qwen4 { namespace {
using namespace core;

// kernel: the table's. outputs of a thread group, its SIMD groups, rows of a pass
Way last(const char * name, std::string kernel, int outputs, int simds, int pass, bool unit, double error) {
    return {"qwen4.last", name, false, 1, ROWS, false, {}, {"mix_tiles_norm", "mix_tiles_down", "mix_tiles_up_q8", kernel},
        [=](const Chip & c, const core::Layer & l) { return c.matrices && (!unit || c.unit) && std::string(l["output_hc_down"].type) == "Q8_0" && std::string(l["output_hc_up"].type) == "Q8_0" && std::string(l["output"].type) == "Q6_K"; },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            Pieces piece{p.scratch};
            const Span normed = piece(ROWS*STREAMS*WIDTH), low = piece(ROWS*LOW), input16 = piece(ROWS*WIDTH/2);        // the matrix unit reads FP16
            const int sets = (rows + 7)/8;
            struct Up { uint32_t half_too; };
            e.step("last.norm", "mix_tiles_norm", {p.streams, p.owed, p.amount, l["output_hc_norm"].data, p.added, normed}, groups(STREAMS, rows), MTLSizeMake(128, 1, 1));
            e.wait();
            e.step("last.down", "mix_tiles_down", {l["output_hc_down"].data, normed, low, p.next}, groups(LOW/8, sets), MTLSizeMake(512, 1, 1));
            e.wait();
            e.step("last.up", "mix_tiles_up_q8", {l["output_hc_up"].data, low, normed, p.input, input16}, groups(WIDTH/8, sets), LANES, Up{unit});
            e.wait();
            e.step("last.table", kernel.c_str(), {l["output"].data, unit ? input16 : p.input, p.scores}, groups(TOKENS/outputs, (rows + pass - 1)/pass), MTLSizeMake(size_t(simds)*32, 1, 1));
        }), error};
}
const Register on_unit(last("qwen4.last.unit", "last_unit", 32, 4, ROWS, true, 2e-3));
// Trials: shapes of the table
const Register a(last("qwen4.last.a", "last_dots_2_4", 2, 4, 4, false, 1e-4)), b(last("qwen4.last.b", "last_dots_4_4", 4, 4, 4, false, 1e-4)), c(last("qwen4.last.c", "last_dots_4_8", 4, 8, 4, false, 1e-4)),
    x(last("qwen4.last.x", "last_tiles_2_8", 16, 8, 8, false, 1e-4)), y(last("qwen4.last.y", "last_tiles_2_4", 16, 4, 8, false, 1e-4)), z(last("qwen4.last.z", "last_tiles_1_8", 8, 8, 8, false, 1e-4));
} }
