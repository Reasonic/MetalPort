// The ways of Qwen4's mix: mix_unit.metal for an M5, mix_tiles.metal and mix.metal for the others.
#include "mix.h"
#include "../plain.h"

namespace qwen4 {
using namespace core;

std::vector<std::string> Mix::kernels(Kind kind) {
    if (kind == UNIT) return {"mix_slab_unit", "mix_join_unit"};
    if (kind == TILES) return {"mix_tiles_norm", "mix_tiles_down", "mix_tiles_up"};
    return {"mix_norm", "mix_down", "mix_up", "mix_up_half"};
}
bool Mix::fits(Kind kind, const Chip & c, const Tensor & down, const Tensor & up) { return (kind != UNIT || c.unit) && (kind != TILES || c.matrices) && std::string(down.type) == "Q8_0" && std::string(up.type) == "Q6_K"; }

void Mix::steps(Kind kind, Encoder & e, const Places & p, int rows) const {
    Pieces piece{p.scratch};
    const int outputs = LOW + (amounts ? STREAMS : 0);
    const uint32_t half_too = p.input16.buffer != nil;
    if (kind == UNIT) {
        const Span parts = piece(int64_t(ROWS)*(LOW + STREAMS)*16), squares = piece(ROWS*16), unused = piece(1);
        struct Join { uint32_t amounts, half_too; };
        e.step("mix.slab", "mix_slab_unit", {p.streams, p.owed, p.amount, norm, down, p.added, parts, squares}, groups(2, 16), MTLSizeMake(128, 1, 1), uint32_t(amounts));
        e.wait();
        e.step("mix.join", "mix_join_unit", {parts, squares, norm, up, p.added, p.next, p.input, half_too ? p.input16 : unused}, groups(WIDTH/32), MTLSizeMake(128, 1, 1), Join{amounts, half_too});
        return;
    }
    const Span normed = piece(ROWS*STREAMS*WIDTH), low = piece(ROWS*LOW), unused = piece(1);
    if (kind == TILES) {
        const int sets = (rows + 7)/8;
        struct Up { uint32_t half_too; };
        e.step("mix.norm", "mix_tiles_norm", {p.streams, p.owed, p.amount, norm, p.added, normed}, groups(STREAMS, rows), MTLSizeMake(128, 1, 1));
        e.wait();
        e.step("mix.down", "mix_tiles_down", {down, normed, low, p.next}, groups((outputs + 7)/8, sets), MTLSizeMake(512, 1, 1));
        e.wait();
        e.step("mix.up", "mix_tiles_up", {up, low, normed, p.input, half_too ? p.input16 : unused}, groups(WIDTH/8, sets), LANES, Up{half_too});
        return;
    }
    const int passes = (rows + 3)/4;
    e.step("mix.norm", "mix_norm", {p.streams, p.owed, p.amount, norm, p.added, normed}, groups(STREAMS*rows), MTLSizeMake(WIDTH/4, 1, 1));
    e.wait();
    e.step("mix.down", "mix_down", {down, normed, low, p.next}, groups(outputs/2, passes), MTLSizeMake(128, 1, 1));
    e.wait();
    if (half_too) e.step("mix.up", "mix_up_half", {up, low, normed, p.input, p.input16}, groups(WIDTH, passes), LANES);
    else e.step("mix.up", "mix_up", {up, low, normed, p.input}, groups(WIDTH, passes), LANES);
}

namespace {
Way mix(const char * name, int from, Mix::Kind kind, double error) {
    return {"qwen4.mix", name, false, from, ROWS, false, {}, Mix::kernels(kind), [=](const Chip & c, const core::Layer & l) { return Mix::fits(kind, c, l["hc_ffn_down_inject"], l["hc_ffn_up"]); },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            const std::string n = p.second ? "hc_ffn_" : "hc_attn_";
            Mix{l[(n + "norm").c_str()].data, l[(n + "down_inject").c_str()].data, l[(n + "up").c_str()].data}.steps(kind, e, p, rows);
        }), error};
}
const Register unit(mix("qwen4.mix.unit", 1, Mix::UNIT, 2e-3)), tiles(mix("qwen4.mix.tiles", 5, Mix::TILES, 1e-4)), dots(mix("qwen4.mix.dots", 1, Mix::DOTS, 1e-4));
} }
