// The ways of Qwen4's mix for up to 16 rows: mix_tiles.metal on every chip with 8x8 matrices, then mix_unit.metal and mix.metal.
#include "../qwen4.h"
#include "../plain.h"

namespace qwen4 { namespace {
using namespace core;

bool as_in_the_file(const core::Layer & l) { return std::string(l["hc_ffn_down_inject"].type) == "Q8_0" && std::string(l["hc_ffn_up"].type) == "Q6_K"; }
struct Weights { Span norm, down, up; };
Weights weights(const Layer & l, const Places & p) {
    const std::string n = p.second ? "hc_ffn_" : "hc_attn_";
    return {l[(n + "norm").c_str()].data, l[(n + "down_inject").c_str()].data, l[(n + "up").c_str()].data};
}

// From one row on: the dot products below are faster for up to 4 rows, but they add up in another order, and then the number of rows can turn a word
const Register tiles({"qwen4.mix", "qwen4.mix.tiles", false, 1, ROWS, false, {}, {"mix_tiles_norm", "mix_tiles_down", "mix_tiles_up"},
    [](const Chip & c, const core::Layer & l) { return c.matrices && as_in_the_file(l); },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        const Weights w = weights(l, p);
        Pieces piece{p.scratch};
        const Span normed = piece(rows*STREAMS*WIDTH), low = piece(rows*LOW), unused = piece(1);
        const int sets = (rows + 7)/8;
        struct Up { uint32_t half_too; };
        e.step("mix.norm", "mix_tiles_norm", {p.streams, p.owed, p.amount, w.norm, p.added, normed}, groups(STREAMS, rows), MTLSizeMake(128, 1, 1));
        e.wait();
        e.step("mix.down", "mix_tiles_down", {w.down, normed, low, p.next}, groups((LOW + STREAMS + 7)/8, sets), MTLSizeMake(512, 1, 1));
        e.wait();
        e.step("mix.up", "mix_tiles_up", {w.up, low, normed, p.input, p.input16.buffer ? p.input16 : unused}, groups(WIDTH/8, sets), LANES, Up{uint32_t(p.input16.buffer != nil)});
    }), 1e-4});

// Behind the tiles: on an M5 it takes 63 us at 8 rows and they take 52, and with them both Macs have the same bits
const Register unit({"qwen4.mix", "qwen4.mix.unit", false, 1, ROWS, false, {}, {"mix_slab_unit", "mix_join_unit"},
    [](const Chip & c, const core::Layer & l) { return c.unit && as_in_the_file(l); },
    steps([](Encoder & e, const Layer & l, const Places & p, int) {
        const Weights w = weights(l, p);
        Pieces piece{p.scratch};
        const Span parts = piece(int64_t(ROWS)*(LOW + STREAMS)*16), squares = piece(ROWS*16), unused = piece(1);
        struct Join { uint32_t amounts, half_too; };
        e.step("mix.slab", "mix_slab_unit", {p.streams, p.owed, p.amount, w.norm, w.down, p.added, parts, squares}, groups(2, 16), MTLSizeMake(128, 1, 1), uint32_t(1));
        e.wait();
        e.step("mix.join", "mix_join_unit", {parts, squares, w.norm, w.up, p.added, p.next, p.input, p.input16.buffer ? p.input16 : unused}, groups(WIDTH/32), MTLSizeMake(128, 1, 1), Join{1, uint32_t(p.input16.buffer != nil)});
    }), 2e-3});

const Register dots({"qwen4.mix", "qwen4.mix.dots", false, 1, ROWS, false, {}, {"mix_norm", "mix_down", "mix_up", "mix_up_half"},
    [](const Chip &, const core::Layer & l) { return as_in_the_file(l); },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        const Weights w = weights(l, p);
        Pieces piece{p.scratch};
        const Span normed = piece(ROWS*STREAMS*WIDTH), low = piece(ROWS*LOW);
        const int passes = (rows + 3)/4;
        e.step("mix.norm", "mix_norm", {p.streams, p.owed, p.amount, w.norm, p.added, normed}, groups(STREAMS*rows), MTLSizeMake(WIDTH/4, 1, 1));
        e.wait();
        e.step("mix.down", "mix_down", {w.down, normed, low, p.next}, groups((LOW + STREAMS)/2, passes), MTLSizeMake(128, 1, 1));
        e.wait();
        if (p.input16.buffer) e.step("mix.up", "mix_up_half", {w.up, low, normed, p.input, p.input16}, groups(WIDTH, passes), LANES);
        else e.step("mix.up", "mix_up", {w.up, low, normed, p.input}, groups(WIDTH, passes), LANES);
    }), 1e-4});
} }
