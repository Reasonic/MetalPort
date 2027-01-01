// Qwen4's mix in 2 steps, see mix.metal.
#include "../qwen4.h"
#include "../plain.h"

namespace qwen4 { namespace {
using namespace core;

// threads: lanes of a thread group of the first step, each has one output
Way two(const char * name, int threads) {
    const std::string slab = "mix_slab_" + std::to_string(threads) + "_";
    return {"qwen4.mix", name, false, 1, ROWS, false, {}, {slab + "4", slab + "8", "mix_join_4", "mix_join_8"},
        [](const Chip &, const core::Layer & l) { return std::string(l["hc_ffn_down_inject"].type) == "Q8_0" && std::string(l["hc_ffn_up"].type) == "Q6_K"; },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            const std::string n = p.second ? "hc_ffn_" : "hc_attn_";
            const Tensor & norm = l[(n + "norm").c_str()], & down = l[(n + "down_inject").c_str()], & up = l[(n + "up").c_str()];
            Pieces piece{p.scratch};
            const int sets = (rows + 7)/8, many = sets*8;
            const Span parts = piece(int64_t(many)*(LOW + STREAMS)*16), squares = piece(many*16), unused = piece(1);
            const char * most = rows <= 4 ? "4" : "8";
            struct Join { uint32_t amounts, half_too; };
            e.step("mix.slab", (slab + most).c_str(), {p.streams, p.owed, p.amount, norm.data, down.data, p.added, parts, squares}, MTLSizeMake(LOW/threads, 16, sets), MTLSizeMake(threads, 1, 1), uint32_t(1));
            e.wait();
            e.step("mix.join", (std::string("mix_join_") + most).c_str(), {parts, squares, norm.data, up.data, p.added, p.next, p.input, p.input16.buffer ? p.input16 : unused}, groups(WIDTH/32, sets), MTLSizeMake(128, 1, 1),
                Join{1, uint32_t(p.input16.buffer != nil)});
        }), 1e-4};
}
// The same on the matrix unit of an M5, see mix_unit.metal
Way unit() {
    Way w = two("qwen4.mix.unit", 128);
    w.functions = {"mix_slab_unit", "mix_join_unit"};
    w.fits = [fits = w.fits](const Chip & c, const core::Layer & l) { return c.unit && fits(c, l); };
    w.encode = steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        const std::string n = p.second ? "hc_ffn_" : "hc_attn_";
        const Tensor & norm = l[(n + "norm").c_str()], & down = l[(n + "down_inject").c_str()], & up = l[(n + "up").c_str()];
        Pieces piece{p.scratch};
        const Span parts = piece(int64_t(ROWS)*(LOW + STREAMS)*16), squares = piece(ROWS*16), unused = piece(1);
        struct Join { uint32_t amounts, half_too; };
        e.step("mix.slab", "mix_slab_unit", {p.streams, p.owed, p.amount, norm.data, down.data, p.added, parts, squares}, groups(2, 16), MTLSizeMake(128, 1, 1), uint32_t(1));
        e.wait();
        e.step("mix.join", "mix_join_unit", {parts, squares, norm.data, up.data, p.added, p.next, p.input, p.input16.buffer ? p.input16 : unused}, groups(WIDTH/32), MTLSizeMake(128, 1, 1), Join{1, uint32_t(p.input16.buffer != nil)});
    });
    w.error = 2e-3;
    return w;
}
const Register on_unit(unit()), two128(two("qwen4.mix.two", 128)), two64(two("qwen4.mix.two64", 64));
} }
