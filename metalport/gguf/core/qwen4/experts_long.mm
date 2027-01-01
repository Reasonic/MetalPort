// The way of Qwen4's experts for a piece of a prompt. Kernels in experts_long.metal. Written for the M4 Max.
#include "../qwen4.h"
#include "../plain.h"
#include "../engine.h"
#include <vector>

namespace qwen4 { namespace {
using namespace core;
constexpr int LONGEST = 512;                    // rows of a piece. Becomes core's WIDEST
const MTLSize GROUP = MTLSizeMake(256, 1, 1);

bool as_in_the_file(const core::Layer & l) {
    for (const char * n : {"ffn_gate_exps", "ffn_up_exps"}) if (l[n].type != "IQ4_XS") return false;
    for (const char * n : {"ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"}) if (l[n].type != "Q8_0") return false;
    for (const char * n : {"ffn_gate_inp", "ffn_gate_inp_shexp"}) if (l[n].type != "F32") return false;
    return l["ffn_down_exps"].type == "Q4_K";
}
std::vector<std::string> kernels() {
    std::vector<std::string> all = {"experts_long_choice", "experts_long_sort", "experts_long_sum"};
    for (const char * n : {"router", "shared", "shared_down", "glu", "down"}) for (int rows : {8, 16, 24, 32}) all.push_back(std::string("experts_long_") + n + "_" + std::to_string(rows));
    return all;
}
// Whole tiles of 32 rows, and the rest as one tile of 8, 16 or 24: f(rows of a tile, its first row, tiles)
template<class F> void in_tiles(int rows, F f) {
    if (rows >= 32) f(32, 0, rows/32);
    if (rows%32) f((rows%32 + 7)/8*8, rows/32*32, 1);
}
std::string sized(const char * name, int rows) { return std::string("experts_long_") + name + "_" + std::to_string(rows); }

// A step whose number of groups an earlier step has written. Only until Encoder::step takes a span for it (core's part of the long pieces)
void counted(Encoder & e, const char * name, const std::string & function, std::initializer_list<Span> spans, Span number) {
    id<MTLComputePipelineState> p = e.engine->pipeline(function, (e.rows + e.round - 1)/e.round*e.round);
    if (e.engine->walking) return;
    need(!e.gate, "a step with counted groups in a round");
    id<MTLCommandBuffer> alone = nil;
    auto to = e.enc;
    if (e.engine->trace) { alone = [e.engine->queue commandBuffer]; to = [alone computeCommandEncoder]; }
    [to setComputePipelineState:p];
    [to setBuffer:e.check.buffer offset:e.check.at atIndex:0];
    int i = 1;
    for (const auto & s : spans) [to setBuffer:s.buffer offset:s.at atIndex:NSUInteger(i++)];
    [to dispatchThreadgroupsWithIndirectBuffer:number.buffer indirectBufferOffset:number.at threadsPerThreadgroup:GROUP];
    ++e.steps; e.open = true;
    if (!alone) return;
    [to endEncoding]; [alone commit]; [alone waitUntilCompleted];
    if (alone.error) fail("%s: %s", name, alone.error.localizedDescription.UTF8String);
    auto & t = e.engine->times[name]; t.first += alone.GPUEndTime - alone.GPUStartTime; ++t.second;
}

// Six waves: router and shared gate and up, choice and shared down, the order by experts, gate and up, down, the sum.
const Register longer{{
    "qwen4.experts", "qwen4.experts.long", /*exact*/ false, /*from*/ ROWS + 1, /*to*/ LONGEST, /*input16*/ true, {}, kernels(),
    [](const Chip & c, const core::Layer & l) { return c.matrices && !c.unit && c.threadgroup >= 32768 && as_in_the_file(l); },
    steps([](Encoder & e, const Layer & l, const Places & p, int rows) {
        static const uint32_t sizes = [] { const char * s = getenv("CORE_LONG_TILES"); return uint32_t(s ? atoi(s) : 30) | 16; }();       // for trials: bit i for tiles of 8*i rows
        constexpr size_t LIST = 24*4, SORTED = LIST + 4*256*12 + 2*LONGEST*CHOSEN*4;
        const int all = (rows + 7)/8*8, places = rows*CHOSEN;
        Pieces piece{p.scratch};
        const Span logits = piece(all*EXPERTS), gate = piece(all), share = piece(places), list = piece(int64_t(SORTED/4)), both = piece(all*INNER/2), shared = piece(all*WIDTH), middle = piece(places*INNER/2),
            sums = piece(places*(INNER/16)), down = piece(int64_t(places)*WIDTH/2);
        const auto tiles = [&](const char * name, const char * function, std::initializer_list<Span> spans, int width) {
            in_tiles(rows, [&](int n, int first, int count) { e.step(name, sized(function, n).c_str(), spans, MTLSizeMake(size_t(width), size_t(count), 1), GROUP, uint32_t(first)); });
        };
        tiles("experts.router", "router", {l["ffn_gate_inp"].data, l["ffn_gate_inp_shexp"].data, p.input16, logits, gate}, EXPERTS/8 + 1);
        tiles("experts.shared", "shared", {l["ffn_gate_shexp"].data, l["ffn_up_shexp"].data, p.input16, both}, INNER/16);
        e.wait();
        e.step("experts.choice", "experts_long_choice", {logits, p.chosen, share}, MTLSizeMake(size_t(all/8), 1, 1), GROUP);
        tiles("experts.shared_down", "shared_down", {l["ffn_down_shexp"].data, both, shared}, WIDTH/32);
        e.wait();
        e.step("experts.sort", "experts_long_sort", {p.chosen, list}, MTLSizeMake(1, 1, 1), GROUP, sizes);
        e.wait();
        for (int i = 0; i < 4; ++i) if (sizes >> (i + 1) & 1) counted(e, "experts.glu", sized("glu", 8*i + 8), {l["ffn_gate_exps"].data, l["ffn_up_exps"].data, p.input16, list, middle, sums}, list + size_t(i)*12);
        e.wait();
        for (int i = 0; i < 4; ++i) if (sizes >> (i + 1) & 1) counted(e, "experts.down", sized("down", 8*i + 8), {l["ffn_down_exps"].data, middle, sums, list, down}, list + size_t(4 + i)*12);
        e.wait();
        e.step("experts.sum", "experts_long_sum", {down, list, share, shared, gate, p.owed}, MTLSizeMake(WIDTH/1024, size_t(rows), 1), GROUP);
    }),
    /*error*/ 3e-3, /*tokens*/ 1 << 30, /*round*/ LONGEST,
}};
} }
