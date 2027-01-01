// The ways of Qwen4's delta net for pieces of a prompt: its products are those of piece.h, what lies between them is delta_piece.metal. Fast mode: inputs and weights of the products are FP16.
#include "../qwen4.h"
#include "piece.h"

namespace qwen4 { namespace {
using namespace core;

Way way(const char * name, bool unit, double error) {
    std::vector<std::string> functions{"delta_piece_heads", "delta_piece_gates", "delta_piece_state", "delta_piece_gate"};
    for (const char * type : {"Q5_K", "Q8_0"}) for (const auto & f : tile_names(product_name(type, unit), unit ? 16 : 8)) functions.push_back(f);
    return {"qwen4.delta", name, false, ROWS + 1, WIDEST, true, {}, functions,
        [=](const Chip & c, const core::Layer & l) { return (unit ? c.unit : c.matrices) && l["attn_qkv_gate"].type == "Q5_K" && l["ssm_out"].type == "Q8_0" && l["ssm_beta_alpha"].type == "Q8_0"; },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            constexpr int ALL = CHANNELS + VALUES*HEAD, SET = 8;
            const int room = (rows + 15)/16*16, sets = (rows + SET - 1)/SET;
            Pieces piece{p.scratch};            // 55 of 64 MB with 512 rows
            const Span products = piece(int64_t(room)*ALL), ba = piece(room*2*VALUES), gates = piece(rows*2*VALUES), q = piece(rows*KEYS*HEAD), k = piece(rows*KEYS*HEAD), v = piece(rows*VALUES*HEAD),
                sums = piece(rows*VALUES*HEAD), gated = piece(room*VALUES*HEAD/2);
            piece_product(e, "delta.input", l["attn_qkv_gate"], p.input16, WIDTH, products, ALL, rows, unit);
            piece_product(e, "delta.ba", l["ssm_beta_alpha"], p.input16, WIDTH, ba, 2*VALUES, rows, unit);
            e.wait();
            each(e, p, [&](const Keep & own, const Guest & g, Span) {
                e.step("delta.heads", "delta_piece_heads", {products, own.window[1 - g.turn], own.window[g.turn], l["ssm_conv1d"].data, q, k, v}, groups(CHANNELS/HEAD, sets), LANES);
                e.step("delta.gates", "delta_piece_gates", {ba, l["ssm_dt"].data, l["ssm_a"].data, gates}, groups(rows), LANES);
            });
            e.wait();
            each(e, p, [&](const Keep & own, const Guest & g, Span) {
                const int now = g.turn, old = 1 - now;
                e.step("delta.state", "delta_piece_state", {own.state[old], own.state[now], own.keys[old], own.values[old], own.gates[old], q, k, v, gates, sums}, groups(HEAD/4, VALUES), LANES);
            });
            e.wait();
            each(e, p, [&](const Keep &, const Guest &, Span) { e.step("delta.gate", "delta_piece_gate", {sums, l["ssm_norm"].data, products, gated}, groups(VALUES, sets), LANES); });
            e.wait();
            piece_product(e, "delta.output", l["ssm_out"], gated, VALUES*HEAD, p.owed, WIDTH, rows, unit);
        }), error, 1 << 30, WIDEST};
}
const Register unit(way("qwen4.delta.piece_unit", true, 3e-3)), tiles(way("qwen4.delta.piece", false, 3e-3));
} }
