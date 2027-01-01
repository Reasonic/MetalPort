// The way of Qwen4's experts for a piece of a prompt. Kernels in experts_long.metal. Written for the M4 Max.
#include "../qwen4.h"
#include "../plain.h"
#include "../engine.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace qwen4 { namespace {
using namespace core;
const MTLSize GROUP = MTLSizeMake(256, 1, 1);

bool as_in_the_file(const core::Layer & l) {
    for (const char * n : {"ffn_gate_exps", "ffn_up_exps"}) if (l[n].type != "IQ4_XS") return false;
    for (const char * n : {"ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"}) if (l[n].type != "Q8_0") return false;
    for (const char * n : {"ffn_gate_inp", "ffn_gate_inp_shexp"}) if (l[n].type != "F32") return false;
    return l["ffn_down_exps"].type == "Q4_K";
}
std::vector<std::string> kernels() {
    std::vector<std::string> all = {"experts_long_choice", "experts_long_sort", "experts_long_sum"};
    for (const char * n : {"router", "shared", "shared_down", "glu16", "glu8", "down32", "down16", "down8"}) for (int rows : {8, 16, 24, 32}) all.push_back(std::string("experts_long_") + n + "_" + std::to_string(rows));
    return all;
}
// Whole tiles of 32 rows, and the rest as one tile of 8, 16 or 24: f(rows of a tile, its first row, tiles)
template<class F> void in_tiles(int rows, F f) {
    if (rows >= 32) f(32, 0, rows/32);
    if (rows%32) f((rows%32 + 7)/8*8, rows/32*32, 1);
}
std::string sized(const char * name, int rows) { return std::string("experts_long_") + name + "_" + std::to_string(rows); }

// Six waves: router and shared gate and up, choice and shared down, the order by experts, gate and up, down, the sum.
const Register longer{{
    "qwen4.experts", "qwen4.experts.long", /*exact*/ false, /*from*/ ROWS + 1, /*to*/ WIDEST, /*input16*/ true, {}, kernels(),
    [](const Chip & c, const core::Layer & l) { return c.matrices && !c.unit && c.threadgroup >= 32768 && as_in_the_file(l); },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        static const uint32_t sizes = [] { const char * s = getenv("CORE_LONG_TILES"); return uint32_t(s ? atoi(s) : 30) | 16; }();       // for trials: bit 0 for tiles of 1 or 2 rows, bit i for 8*i
        // Without the small tile (31 has it): it adds in another order than the 8x8 matrices, and which rows get it depends on the piece. So a prompt divided at another place, as in a chat that goes on, had other bits
        static const std::array<uint32_t, 2> wide = [] { const char * s = getenv("CORE_LONG_OUT"); std::array<uint32_t, 2> w = {8, 32};          // outputs of a tile, for trials: glu 16 or 8, down 32, 16 or 8
            if (s && (sscanf(s, "%u %u", &w[0], &w[1]) != 2 || (w[0] != 8 && w[0] != 16) || (w[1] != 8 && w[1] != 16 && w[1] != 32))) fail("CORE_LONG_OUT: 16 or 8, and 32, 16 or 8"); return w; }();
        static const std::string glu = "glu" + std::to_string(wide[0]), narrow = "down" + std::to_string(wide[1]);
        static const int ROWS_OF[5] = {8, 16, 24, 32, 2};
        static const char * const NAMES[2][5] = {{"experts.glu_8", "experts.glu_16", "experts.glu_24", "experts.glu_32", "experts.glu_2"}, {"experts.down_8", "experts.down_16", "experts.down_24", "experts.down_32", "experts.down_2"}};
        constexpr size_t TILES = 512, SORTED = 2*5*12 + 5*TILES*12 + 2*WIDEST*CHOSEN*4;            // as `Sorted` in the kernels: first the groups of each size, for glu and for down
        const int all = (rows + 7)/8*8, places = rows*CHOSEN;
        Pieces piece{p.scratch};
        const Span logits = piece(all*EXPERTS), gate = piece(all), share = piece(places), list = piece(int64_t(SORTED/4)), both = piece(all*INNER/2), shared = piece(all*WIDTH), middle = piece(places*INNER/2),
            sums = piece(places*(INNER/8)), down = piece(int64_t(places)*WIDTH/2), users = piece(EXPERTS*WIDEST/32);
        const auto tiles = [&](const char * name, const char * function, std::initializer_list<Span> spans, int width) {
            in_tiles(rows, [&](int n, int first, int count) { e.step(name, sized(function, n).c_str(), spans, MTLSizeMake(size_t(width), size_t(count), 1), GROUP, uint32_t(first)); });
        };
        tiles("experts.router", "router", {l["ffn_gate_inp"].data, l["ffn_gate_inp_shexp"].data, p.input16, logits, gate}, EXPERTS/8 + 1);
        tiles("experts.shared", "shared", {l["ffn_gate_shexp"].data, l["ffn_up_shexp"].data, p.input16, both}, INNER/16);
        e.wait();
        e.step("experts.choice", "experts_long_choice", {logits, p.chosen, share}, MTLSizeMake(size_t(all/8), 1, 1), GROUP);
        tiles("experts.shared_down", "shared_down", {l["ffn_down_shexp"].data, both, shared}, WIDTH/32);
        e.wait();
        e.step("experts.sort", "experts_long_sort", {p.chosen, list, users}, MTLSizeMake(1, 1, 1), GROUP, sizes | uint32_t(INNER)/wide[0] << 8 | uint32_t(WIDTH)/wide[1] << 16);
        e.wait();
        const auto used = [](int i) { return sizes >> (i == 4 ? 0 : i + 1) & 1; };
        for (int i = 0; i < 5; ++i) if (used(i)) e.step(NAMES[0][i], (i == 4 ? std::string("experts_long_glu_2") : sized(glu.c_str(), ROWS_OF[i])).c_str(), {l["ffn_gate_exps"].data, l["ffn_up_exps"].data, p.input16, list, middle, sums}, list + size_t(i)*12, GROUP);
        e.wait();
        for (int i = 0; i < 5; ++i) if (used(i)) e.step(NAMES[1][i], (i == 4 ? std::string("experts_long_down_2") : sized(narrow.c_str(), ROWS_OF[i])).c_str(), {l["ffn_down_exps"].data, middle, sums, list, down}, list + size_t(5 + i)*12, GROUP);
        e.wait();
        e.step("experts.sum", "experts_long_sum", {down, list, share, shared, gate, p.owed}, MTLSizeMake(WIDTH/1024, size_t(rows), 1), GROUP);
    }),
    /*error*/ 3e-3, /*tokens*/ 1 << 30, /*round*/ WIDEST,
}};
} }
