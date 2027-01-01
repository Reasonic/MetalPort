// Qwen4's mix in 3 steps with 8x8 matrices, see mix_tiles.metal.
#include "../qwen4.h"
#include "../plain.h"

namespace qwen4 { namespace {
using namespace core;

Way tiles(const char * name, int together) {        // together: SIMD groups that share the inputs of 8 outputs
    const std::string down = "mix_tiles_down_" + std::to_string(together);
    return {"qwen4.mix", name, false, 1, ROWS, false, {}, {"mix_tiles_norm", down, "mix_tiles_up"},
        [](const Chip & c, const core::Layer & l) { return c.matrices && std::string(l["hc_ffn_down_inject"].type) == "Q8_0" && std::string(l["hc_ffn_up"].type) == "Q6_K"; },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            const std::string n = p.second ? "hc_ffn_" : "hc_attn_";
            Pieces piece{p.scratch};
            const Span normed = piece(rows*STREAMS*WIDTH), low = piece(rows*LOW), unused = piece(1);
            const int sets = (rows + 7)/8;
            struct Up { uint32_t half_too; };
            e.step("mix.norm", "mix_tiles_norm", {p.streams, p.owed, p.amount, l[(n + "norm").c_str()].data, p.added, normed}, groups(STREAMS, rows), MTLSizeMake(128, 1, 1));
            e.wait();
            e.step("mix.down", down.c_str(), {l[(n + "down_inject").c_str()].data, normed, low, p.next}, groups((LOW + STREAMS + 7)/8, sets), MTLSizeMake(size_t(together)*32, 1, 1));
            e.wait();
            e.step("mix.up", "mix_tiles_up", {l[(n + "up").c_str()].data, low, normed, p.input, p.input16.buffer ? p.input16 : unused}, groups(WIDTH/8, sets), LANES, Up{uint32_t(p.input16.buffer != nil)});
        }), 1e-4};
}
const Register tiles8(tiles("qwen4.mix.tiles", 8)), tiles4(tiles("qwen4.mix.tiles4", 4)), tiles16(tiles("qwen4.mix.tiles16", 16));
} }
