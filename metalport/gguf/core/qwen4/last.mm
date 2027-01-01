// The ways of Qwen4's last part: a mix without amounts, then the output table, see last.metal and last_unit.metal.
#include "mix.h"
#include "../plain.h"

namespace qwen4 { namespace {
using namespace core;

// kernel: the table's. outputs of a thread group, its SIMD groups, rows of a pass
Way last(const char * name, int from, Mix::Kind kind, std::string kernel, int outputs, int simds, int pass, double error) {
    auto functions = Mix::kernels(kind);
    functions.push_back(kernel);
    return {"qwen4.last", name, false, from, ROWS, false, {}, functions, [=](const Chip & c, const core::Layer & l) { return Mix::fits(kind, c, l["output_hc_down"], l["output_hc_up"]) && std::string(l["output"].type) == "Q6_K"; },
        steps([=](Encoder & e, const Layer & l, const Places & all, int rows) {
            Places p = all;
            Pieces piece{all.scratch};
            if (kind == Mix::UNIT) p.input16 = piece(ROWS*WIDTH/2);         // what the matrix unit reads
            p.scratch = piece(0);
            Mix{l["output_hc_norm"].data, l["output_hc_down"].data, l["output_hc_up"].data, false}.steps(kind, e, p, rows);
            e.wait();
            e.step("last.table", kernel.c_str(), {l["output"].data, kind == Mix::UNIT ? p.input16 : p.input, p.scores}, groups(TOKENS/outputs, (rows + pass - 1)/pass), MTLSizeMake(size_t(simds)*32, 1, 1));
        }), error};
}
const Register on_unit(last("qwen4.last.unit", 1, Mix::UNIT, "last_unit", 32, 4, ROWS, 2e-3));
// Trials: shapes of the table
const Register a(last("qwen4.last.a", 1, Mix::DOTS, "last_dots_2_4", 2, 4, 4, 1e-4)), b(last("qwen4.last.b", 1, Mix::DOTS, "last_dots_4_4", 4, 4, 4, 1e-4)), c(last("qwen4.last.c", 1, Mix::DOTS, "last_dots_4_8", 4, 8, 4, 1e-4)),
    x(last("qwen4.last.x", 1, Mix::TILES, "last_tiles_2_8", 16, 8, 8, 1e-4)), y(last("qwen4.last.y", 1, Mix::TILES, "last_tiles_2_4", 16, 4, 8, 1e-4)), z(last("qwen4.last.z", 1, Mix::TILES, "last_tiles_1_8", 8, 8, 8, 1e-4));
} }
