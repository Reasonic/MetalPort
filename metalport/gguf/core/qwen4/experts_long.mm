// The way of Qwen4's experts for a piece of a prompt. Kernels in experts_long.metal. Written for the M4 Max.
#include "experts_long.h"
#include "../engine.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace qwen4 {
using namespace core;

LongForm long_form = [] {
    LongForm f;
    if (const char * v = getenv("CORE_LONG_TILES")) f.tiles = atoi(v);
    if (const char * v = getenv("CORE_LONG_OUT")) need(sscanf(v, "%d %d %d", &f.glu, &f.down, &f.inputs) >= 2, "CORE_LONG_OUT: outputs for gate and up, for down, and the inputs of a SIMD group for down");
    if (const char * v = getenv("CORE_LONG_BESIDE")) f.beside = atoi(v);
    if (const char * v = getenv("CORE_LONG_WHOLE")) f.whole = atoi(v);
    return f;
}();

LongPlaces::LongPlaces(Span scratch, int rows) {
    const int all = (rows + 7)/8*8, places = rows*CHOSEN;
    Pieces piece{scratch};
    logits = piece(all*EXPERTS); gate = piece(all); share = piece(places); list = piece(int64_t(SORTED/4)); both = piece(all*INNER/2); shared = piece(all*WIDTH); middle = piece(places*INNER/2);
    sums = piece(places*(INNER/8)); down = piece(int64_t(places)*WIDTH/2); users = piece(EXPERTS*WIDEST/32);
}

namespace {
const MTLSize GROUP = MTLSizeMake(256, 1, 1);

bool as_in_the_file(const core::Layer & l) {
    for (const char * n : {"ffn_gate_exps", "ffn_up_exps"}) if (l[n].type != "IQ4_XS") return false;
    for (const char * n : {"ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"}) if (l[n].type != "Q8_0") return false;
    for (const char * n : {"ffn_gate_inp", "ffn_gate_inp_shexp"}) if (l[n].type != "F32") return false;
    return l["ffn_down_exps"].type == "Q4_K";
}
std::vector<std::string> kernels() {
    std::vector<std::string> all = {"experts_long_choice", "experts_long_sort", "experts_long_sum"};
    for (const char * n : {"router", "shared", "shared_down", "glu16", "glu8", "down32_64", "down32_128", "down32_256", "down16_128", "down16_256"}) for (int rows : {8, 16, 24, 32}) all.push_back(std::string("experts_long_") + n + "_" + std::to_string(rows));
    for (int rows : {8, 16, 24, 32}) all.push_back("experts_down_shared_" + std::to_string(rows));
    return all;
}
// Whole tiles of 32 rows, and the rest as one tile of 8, 16 or 24: f(rows of a tile, its first row, tiles)
template<class F> void in_tiles(int rows, F f) {
    if (rows >= 32) f(32, 0, rows/32);
    if (rows%32) f((rows%32 + 7)/8*8, rows/32*32, 1);
}
std::string sized(const char * name, int rows) { return std::string("experts_long_") + name + "_" + std::to_string(rows); }

// Six waves: router, choice, the order by experts beside the shared gate and up, gate and up beside the shared down, down, the sum.
const Register longer{{
    "qwen4.experts", "qwen4.experts.long", /*exact*/ false, /*from*/ ROWS + 1, /*to*/ WIDEST, /*input16*/ true, {}, kernels(),
    [](const Chip & c, const core::Layer & l) { return c.matrices && !c.unit && c.threadgroup >= 32768 && as_in_the_file(l); },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        static const char * const NAMES[2][4] = {{"experts.glu_8", "experts.glu_16", "experts.glu_24", "experts.glu_32"}, {"experts.down_8", "experts.down_16", "experts.down_24", "experts.down_32"}};
        const auto & f = long_form;
        const std::string glu = "experts_long_glu" + std::to_string(f.glu) + "_", narrow = f.whole ? "experts_down_shared_" : "experts_long_down" + std::to_string(f.down) + "_" + std::to_string(f.inputs) + "_";
        const LongPlaces at(p.scratch, rows);
        const auto tiles = [&](const char * name, const char * function, std::initializer_list<Span> spans, int width) {
            in_tiles(rows, [&](int n, int first, int count) { e.step(name, sized(function, n).c_str(), spans, MTLSizeMake(size_t(width), size_t(count), 1), GROUP, uint32_t(first)); });
        };
        // an expert's rows in tiles: how many there are of each size is in the list
        const auto sorted = [&](int second, const std::string & function, std::initializer_list<Span> spans) {
            for (int i = 0; i < 4; ++i) if (i == 3 || f.tiles >> (i + 1) & 1) e.step(NAMES[second][i], (function + std::to_string(8*(i + 1))).c_str(), spans, at.list + size_t(4*second + i)*12, GROUP);
        };
        const auto shared = [&] { tiles("experts.shared", "shared", {l["ffn_gate_shexp"].data, l["ffn_up_shexp"].data, p.input16, at.both}, INNER/16); };
        const auto shared_down = [&] { tiles("experts.shared_down", "shared_down", {l["ffn_down_shexp"].data, at.both, at.shared}, WIDTH/32); };
        tiles("experts.router", "router", {l["ffn_gate_inp"].data, l["ffn_gate_inp_shexp"].data, p.input16, at.logits, at.gate}, EXPERTS/8 + 1);
        if (!f.beside) shared();
        e.wait();
        e.step("experts.choice", "experts_long_choice", {at.logits, p.chosen, at.share}, MTLSizeMake(size_t((rows + 7)/8), 1, 1), GROUP);
        if (!f.beside) shared_down();
        e.wait();
        // groups of a tile: gate and up have 8 SIMD groups for the same outputs, down has one for every f.inputs of its 512 inputs
        const uint32_t groups = uint32_t(INNER/f.glu) << 8 | uint32_t(f.whole ? WIDTH/32 : WIDTH/(f.down*f.inputs/64)) << 16;
        e.step("experts.sort", "experts_long_sort", {p.chosen, at.list, at.users}, MTLSizeMake(1, 1, 1), GROUP, uint32_t(f.tiles | 16) | groups);
        if (f.beside) shared();
        e.wait();
        sorted(0, glu, {l["ffn_gate_exps"].data, l["ffn_up_exps"].data, p.input16, at.list, at.middle, at.sums});
        if (f.beside) shared_down();
        e.wait();
        if (f.whole) sorted(1, narrow, {l["ffn_down_exps"].data, at.middle, at.list, at.down});
        else sorted(1, narrow, {l["ffn_down_exps"].data, at.middle, at.sums, at.list, at.down});
        e.wait();
        e.step("experts.sum", "experts_long_sum", {at.down, at.list, at.share, at.shared, at.gate, p.owed}, MTLSizeMake(WIDTH/1024, size_t(rows), 1), GROUP);
    }),
    /*error*/ 3e-3, /*tokens*/ 1 << 30, /*round*/ WIDEST,
}};
} }
