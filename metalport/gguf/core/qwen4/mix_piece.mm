// The ways of Qwen4's mix for pieces of a prompt: mix_piece_unit.metal for an M5, mix_piece.metal for the others.
#include "../qwen4.h"
#include "piece.h"

namespace qwen4 { namespace {
using namespace core;

Way way(const char * name, bool unit, double error) {
    const std::string down = unit ? "mix_piece_down_unit_" : "mix_piece_down_", up = unit ? "mix_piece_up_unit_" : "mix_piece_up_";
    const int by = unit ? 16 : 8, outputs = unit ? 32 : 16;
    std::vector<std::string> functions{"mix_piece_norm", "mix_piece_amounts"};
    for (const auto & n : {down, up}) for (const auto & f : tile_names(n, by)) functions.push_back(f);
    return {"qwen4.mix", name, false, ROWS + 1, WIDEST, false, {}, functions,
        [=](const Chip & c, const core::Layer & l) { return (unit ? c.unit : c.matrices) && std::string(l["hc_ffn_down_inject"].type) == "Q8_0" && std::string(l["hc_ffn_up"].type) == "Q6_K"; },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            const std::string n = p.second ? "hc_ffn_" : "hc_attn_";
            const Span norm = l[(n + "norm").c_str()].data, w_down = l[(n + "down_inject").c_str()].data, w_up = l[(n + "up").c_str()].data;
            constexpr size_t ALL = STREAMS*WIDTH;
            Pieces piece{p.scratch};
            const int room = (rows + by - 1)/by*by;
            const Span normed = piece(int64_t(room*ALL/2)), low = piece(room*LOW/2), unused = piece(1);
            e.step("mix.norm", "mix_piece_norm", {p.streams, p.owed, p.amount, norm, p.added, normed}, groups(STREAMS, rows), MTLSizeMake(128, 1, 1));
            e.wait();
            in_tiles(rows, by, [&](int t, int first, int tiles) {
                const size_t at = size_t(first);
                e.step("mix.down", (down + std::to_string(t)).c_str(), {w_down, normed + at*ALL*2, low + at*LOW*2}, groups(LOW/outputs, tiles), MTLSizeMake(unit ? 128 : 256, 1, 1));
            });
            e.step("mix.amounts", "mix_piece_amounts", {w_down, normed, p.next}, groups(rows), MTLSizeMake(STREAMS*32, 1, 1));
            e.wait();
            const bool half = p.input16.buffer;
            struct Up { uint32_t full_too, half_too; } which = {1, half};           // full_too: until Places says who wants FP32
            in_tiles(rows, by, [&](int t, int first, int tiles) {
                const size_t at = size_t(first);
                e.step("mix.up", (up + std::to_string(t)).c_str(), {w_up, low + at*LOW*2, normed + at*ALL*2, p.input + at*WIDTH*4, half ? p.input16 + at*WIDTH*2 : unused}, groups(WIDTH/outputs, tiles), MTLSizeMake(128, 1, 1), which);
            });
        }), error, 1 << 30, WIDEST};
}
const Register unit(way("qwen4.mix.piece_unit", true, 2e-3)), tiles(way("qwen4.mix.piece", false, 2e-3));
} }
