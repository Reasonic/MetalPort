// Muse's feed-forward in two steps on chips without a matrix unit. The kernels are in feed.metal.
//
// Rounded: the inputs of down to FP16, as the join does for gate and up. Nothing else.
//
// Why silu(gate)*up fits into FP16 without a factor: a normed row has the length sqrt(6656) before the norm's weights, so a value is at most
// 6656*|gate's row|*|up's row|, both rows times the norm's weights. Calculated from Muse Glimmer 1.5 30B's file that is at most 12,870 in all layers,
// and FP16 goes to 65,504. The usual size is 0.2 and more, far from where FP16 gets coarse. The kernel cuts off at 65,504 in case another file
// has larger weights.
#include "../muse.h"

namespace {

using namespace core;
constexpr size_t VALUES = size_t(ROWS)*muse::INNER*2;       // in the scratch: the inputs of down, then the sum of each 16 of them

const Register two{{
    "muse.feed", "muse.feed.two", /*exact*/ false, /*from*/ 1, /*to*/ 16, /*input16*/ true,
    {{"ffn_gate", "q4.tiles16"}, {"ffn_up", "q4.tiles16"}, {"ffn_down", "q4.tiles16"}},
    {"muse_feed_open_8", "muse_feed_open_16", "muse_feed_down_8", "muse_feed_down_16"},
    [](const Chip & c, const Layer & l) { return c.matrices && !c.unit && l["ffn_gate"].type == "Q4_K" && l["ffn_up"].type == "Q4_K" && l["ffn_down"].type == "Q4_K"; },
    muse::steps([](Encoder & e, const muse::Layer & l, const muse::Places & p, int rows) {
        const Span values = p.scratch, shares = p.scratch + VALUES;
        e.step("gate and up", rows > 8 ? "muse_feed_open_16" : "muse_feed_open_8", {l["ffn_gate"].data, l["ffn_up"].data, p.input16, p.factor, p.sums, values, shares}, muse::INNER/16, 256);
        e.wait();
        e.step("down", rows > 8 ? "muse_feed_down_16" : "muse_feed_down_8", {l["ffn_down"].data, values, shares, p.owed}, muse::WIDTH/16, 256);
    }),
    /*error*/ 3e-3,
}};

}  // namespace
