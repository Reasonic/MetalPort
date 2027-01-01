// The ways of Qwen4's mix for pieces of a prompt: mix_piece_unit.metal for an M5, mix_piece.metal for the others. Kernels are made for multiples of 32 rows.
#include "../qwen4.h"
#include "../plain.h"

namespace qwen4 { namespace {
using namespace core;

Way way(const char * name, bool unit, std::vector<std::string> functions, double error) {
    return {"qwen4.mix", name, false, ROWS + 1, PIECE, false, {}, std::move(functions),
        [=](const Chip & c, const core::Layer & l) { return (unit ? c.unit : c.matrices) && std::string(l["hc_ffn_down_inject"].type) == "Q8_0" && std::string(l["hc_ffn_up"].type) == "Q6_K"; },
        steps([=](Encoder & e, const Layer & l, const Places & p, int some) {
            const std::string n = p.second ? "hc_ffn_" : "hc_attn_";
            const Span norm = l[(n + "norm").c_str()].data, down = l[(n + "down_inject").c_str()].data, up = l[(n + "up").c_str()].data;
            const int rows = (some + 31)/32*32;
            Pieces piece{p.scratch};
            const Span normed = piece(int64_t(rows)*STREAMS*WIDTH/2), low = piece(rows*LOW/2), unused = piece(1);
            struct Up { uint32_t half_too; };
            e.step("mix.norm", "mix_piece_norm", {p.streams, p.owed, p.amount, norm, p.added, normed}, groups(STREAMS, some), MTLSizeMake(128, 1, 1));
            e.wait();
            if (unit) e.step("mix.down", "mix_piece_down_unit", {down, normed, low}, groups(LOW/32, rows/32), MTLSizeMake(128, 1, 1));
            else e.step("mix.down", "mix_piece_down", {down, normed, low, p.next}, groups(LOW/16, rows/32), MTLSizeMake(256, 1, 1), uint32_t(0));
            e.step("mix.amounts", "mix_piece_amounts", {down, normed, low, p.next}, groups(1, rows/32), MTLSizeMake(256, 1, 1), uint32_t(LOW));
            e.wait();
            e.step("mix.up", unit ? "mix_piece_up_unit" : "mix_piece_up", {up, low, normed, p.input, p.input16.buffer ? p.input16 : unused}, groups(WIDTH/(unit ? 32 : 16), rows/32), MTLSizeMake(128, 1, 1), Up{uint32_t(p.input16.buffer != nil)});
        }), error, 1 << 30, 32};
}
const Register unit(way("qwen4.mix.pieces_unit", true, {"mix_piece_norm", "mix_piece_amounts", "mix_piece_down_unit", "mix_piece_up_unit"}, 2e-3)),
    tiles(way("qwen4.mix.pieces", false, {"mix_piece_norm", "mix_piece_amounts", "mix_piece_down", "mix_piece_up"}, 2e-3));
} }
