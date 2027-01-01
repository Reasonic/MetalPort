// Muse's output table in one step on chips without a matrix unit: the product and the soft limit. The kernels are in table.metal.
// Rounded: the input to FP16, by the join, and the minimum of each 256 weights. Nothing else.
#include "../muse.h"

namespace {

using namespace core;
struct Limit { float scale, cap; };

const Register tiles{{
    "muse.table", "muse.table.tiles", /*exact*/ false, /*from*/ 1, /*to*/ 16, /*input16*/ true, {{"output", "q4.tiles16"}}, {"muse_table_8", "muse_table_16"},
    [](const Chip & c, const Layer & l) {
        const Tensor & t = l["output"];
        return c.matrices && !c.unit && t.type == "Q4_K" && t.ne[0] == muse::WIDTH && t.ne[1] == muse::TOKENS;
    },
    muse::steps([](Encoder & e, const muse::Layer & l, const muse::Places & p, int rows) {
        e.step("table", rows > 8 ? "muse_table_16" : "muse_table_8", {l["output"].data, p.input16, p.factor, p.sums, p.scores},
            MTLSizeMake(muse::TOKENS/16, 1, 1), MTLSizeMake(256, 1, 1), Limit{muse::SCALE, p.raw ? 0 : muse::CAP});
    }),
    /*error*/ 1e-3,
}};

}  // namespace
