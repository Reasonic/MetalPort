// The ways of Qwen4's delta net: 3 steps with two waits, see delta.metal and delta_unit.metal.
#include "../qwen4.h"
#include "../plain.h"

namespace qwen4 { namespace {
using namespace core;

// A product's kernel: outputs of a thread group, its SIMD groups, rows of a pass
struct Shape { std::string kernel; int outputs, simds, pass; };
Shape dots(const char * part, int outputs, int simds) { return {std::string("delta_") + part + "_dots_" + std::to_string(outputs) + "_" + std::to_string(simds), outputs, simds, 4}; }
Shape tiles(const char * part, int tiles, int simds) { return {std::string("delta_") + part + "_tiles_" + std::to_string(tiles) + "_" + std::to_string(simds), tiles*8, simds, 8}; }

Way delta(const char * name, int from, Shape in, Shape out, bool unit, bool matrices) {
    return {"qwen4.delta", name, false, from, ROWS, unit, {}, {in.kernel, out.kernel, "delta_middle_4", "delta_middle_8", "delta_middle_16", "plain_product_Q8_0"},
        [=](const Chip & c, const core::Layer & l) { return (!unit || c.unit) && (!matrices || c.matrices) && std::string(l["attn_qkv_gate"].type) == "Q5_K" && std::string(l["ssm_out"].type) == "Q8_0" && std::string(l["ssm_beta_alpha"].type) == "Q8_0"; },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            for (int i = 0; i < p.chats; ++i) if (p.guests[i].tree) return plain_delta(e, l, p, rows);        // the middle step runs through a chain
            constexpr int PRODUCTS = CHANNELS + VALUES*HEAD;
            constexpr size_t F = 4;
            Pieces piece{p.scratch};
            const Span products = piece(ROWS*PRODUCTS), ba = piece(rows*2*VALUES), gated = piece(ROWS*VALUES*HEAD);
            e.step("delta.input", in.kernel.c_str(), {l["attn_qkv_gate"].data, unit ? p.input16 : p.input, products}, groups(PRODUCTS/in.outputs, (rows + in.pass - 1)/in.pass), MTLSizeMake(size_t(in.simds)*32, 1, 1));
            product(e, "delta.ba", l["ssm_beta_alpha"], p.input, WIDTH, ba, 2*VALUES, rows);
            e.wait();
            each(e, p, [&](const Keep & k, const Guest & g, Span) {
                const int now = g.turn, old = 1 - now;
                const size_t row = size_t(g.row)*F, to = row*VALUES*HEAD;
                struct Middle { uint32_t half_too; };
                e.step("delta.middle", g.rows <= 4 ? "delta_middle_4" : g.rows <= 8 ? "delta_middle_8" : "delta_middle_16", {products + row*PRODUCTS, ba + row*2*VALUES, l["ssm_conv1d"].data, l["ssm_dt"].data, l["ssm_a"].data, l["ssm_norm"].data,
                    k.window[old], k.window[now], k.state[old], k.state[now], k.keys[old], k.keys[now], k.values[old], k.values[now], k.gates[old], k.gates[now], gated + to, gated + to/2}, groups(VALUES), MTLSizeMake(512, 1, 1), Middle{unit});
            });
            e.wait();
            e.step("delta.output", out.kernel.c_str(), {l["ssm_out"].data, gated, p.owed}, groups(WIDTH/out.outputs, (rows + out.pass - 1)/out.pass), MTLSizeMake(size_t(out.simds)*32, 1, 1));
        }), unit ? 2e-3 : 1e-4};
}
const Register on_unit(delta("qwen4.delta.unit", 1, {"delta_input_unit", 32, 4, ROWS}, {"delta_output_unit", 32, 4, ROWS}, true, false));
// Trials: shapes of the products
const Register a(delta("qwen4.delta.a", 1, dots("input", 2, 4), dots("output", 2, 4), false, false)), b(delta("qwen4.delta.b", 1, dots("input", 4, 4), dots("output", 4, 4), false, false)),
    c(delta("qwen4.delta.c", 1, dots("input", 4, 8), dots("output", 4, 8), false, false)), d(delta("qwen4.delta.d", 1, dots("input", 2, 8), dots("output", 2, 8), false, false)),
    x(delta("qwen4.delta.x", 1, tiles("input", 2, 8), tiles("output", 1, 16), false, true)), y(delta("qwen4.delta.y", 1, tiles("input", 2, 4), tiles("output", 2, 8), false, true)),
    z(delta("qwen4.delta.z", 1, tiles("input", 1, 8), tiles("output", 1, 8), false, true));
} }
