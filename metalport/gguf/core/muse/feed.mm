// Muse's feed-forward in two steps on chips without a matrix unit. The kernels are in feed.metal.
//
// Rounded: the inputs of down to FP16, as the join does for gate and up. Nothing else.
//
// Why silu(gate)*up fits into FP16 without a factor: a normed row has the length sqrt(6656) before the norm's weights, so a value is at most
// 6656*|gate's row|*|up's row|, both rows times the norm's weights. Calculated from Muse Glimmer 1.5 30B's file that is at most 12,870 in all layers,
// and FP16 goes to 65,504. The usual size is 0.2 and more, far from where FP16 gets coarse. The kernel cuts off at 65,504 in case another file
// has larger weights.
//
// Short prompts: 32 rows are one tile of a prompt, and what is left takes a tile of 8, 16 or 24. llama.cpp's prompt kernel always makes 32, so
// there 41 tokens cost as much as 64. With the same arithmetic in a test of its own (M4 Max, 1 January 2027, products alone, made-up weights),
// gate, up, down and attention's three large products of 52 layers took 117 instead of 203 ms at 24 tokens, 226 instead of 348 at 41, 301 instead
// of 346 at 64 and 595 instead of 642 at 127.
#include "../muse.h"

namespace {

using namespace core;
constexpr size_t VALUES = size_t(PIECE)*muse::INNER*2;      // in the scratch: the inputs of down, then the sum of each 16 of them

// One step for all whole tiles of 32 rows, and one for the rest. f(kernel's rows, first row, tiles)
template<class F> void in_tiles(int rows, F f) {
    if (rows >= 32) f(32, 0, rows/32);
    if (rows%32) f((rows%32 + 7)/8*8, rows/32*32, 1);
}
std::string kernel(const char * name, int rows) { return name + std::to_string(rows); }
const MTLSize LANES = MTLSizeMake(256, 1, 1);

const Register two{{
    "muse.feed", "muse.feed.two", /*exact*/ false, /*from*/ 1, /*to*/ PIECE, /*input16*/ true,
    {{"ffn_gate", "q4.tiles16"}, {"ffn_up", "q4.tiles16"}, {"ffn_down", "q4.tiles16"}},
    {"muse_feed_open_8", "muse_feed_open_16", "muse_feed_open_24", "muse_feed_open_32", "muse_feed_down_8", "muse_feed_down_16", "muse_feed_down_24", "muse_feed_down_32"},
    [](const Chip & c, const Layer & l) { return c.matrices && !c.unit && l["ffn_gate"].type == "Q4_K" && l["ffn_up"].type == "Q4_K" && l["ffn_down"].type == "Q4_K"; },
    muse::steps([](Encoder & e, const muse::Layer & l, const muse::Places & p, int rows) {
        const Span values = p.scratch, shares = p.scratch + VALUES;
        in_tiles(rows, [&](int n, int first, int tiles) {
            const size_t r = size_t(first);
            e.step("gate and up", kernel("muse_feed_open_", n).c_str(), {l["ffn_gate"].data, l["ffn_up"].data, p.input16 + r*muse::WIDTH*2, p.factor + r*4, p.sums + r*(muse::WIDTH/256)*4,
                values + r*muse::INNER*2, shares + r*(muse::INNER/16)*4}, MTLSizeMake(muse::INNER/16, size_t(tiles), 1), LANES);
        });
        e.wait();
        in_tiles(rows, [&](int n, int first, int tiles) {
            const size_t r = size_t(first);
            e.step("down", kernel("muse_feed_down_", n).c_str(), {l["ffn_down"].data, values + r*muse::INNER*2, shares + r*(muse::INNER/16)*4, p.owed + r*muse::WIDTH*4}, MTLSizeMake(muse::WIDTH/16, size_t(tiles), 1), LANES);
        });
    }),
    /*error*/ 3e-3, /*tokens*/ 1 << 30, /*round*/ 8,
}};

}  // namespace
