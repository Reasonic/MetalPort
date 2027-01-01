// The draft's ten conv_proj (6656 x 1664, BF16 in the file) with 8 bits: 111 MB to read in a pass instead of 221. They only make the factors of the draft's
// convolutions, so an error changes guesses, never an answer. The steps are those of draft.join.tiles, with another product.
//
// bf16.i8.tiles16: a tile is 16 outputs x 256 inputs. First for each 32 inputs 32 threads x 16 codes: [outputs fm, 8 + fm][inputs 4*fn.., 4*fn + 4..][4], then 16 scales
// in FP16. A weight is scale*code, a scale is for one output and 256 inputs. Tiles go along the inputs first. The file's numbers can't be had back from it.
#include "../muse_draft.h"
#include "../plain.h"
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>

namespace muse_draft {
namespace {

using namespace core;
constexpr const char * MIX8 = "bf16.i8.tiles16";
constexpr size_t TILE = 4096 + 32;
constexpr MTLSize COLUMNS = {GROUPS, 1, 1};

float number(const uint8_t * bf16) { uint32_t v = 0; memcpy((char *) &v + 2, bf16, 2); float f; memcpy(&f, &v, 4); return f; }

void make(const Chip &, const Tensor & t, const uint8_t * file, uint8_t * to) {
    const size_t inputs = size_t(t.ne[0]), blocks = inputs/256;
    dispatch_apply(size_t(t.ne[1])/16, DISPATCH_APPLY_AUTO, ^(size_t m) {
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t * tile = to + (m*blocks + b)*TILE;
            for (size_t r = 0; r < 16; ++r) {
                const uint8_t * from = file + ((m*16 + r)*inputs + b*256)*2;
                float top = 0;
                for (size_t i = 0; i < 256; ++i) top = std::max(top, std::abs(number(from + 2*i)));
                const __fp16 scale = __fp16(std::max(top/127, 6.1e-5f));                // not below the smallest normal number
                memcpy(tile + 4096 + 2*r, &scale, 2);
                const size_t fm = r%8;
                for (size_t i = 0; i < 256; ++i) {
                    const size_t j = i%32/4, lane = ((fm & 3) << 1) | ((fm & 4) << 2) | ((j >> 1) & 1) | ((j & 4) << 1);
                    tile[i/32*512 + lane*16 + r/8*8 + j%2*4 + i%4] = uint8_t(int8_t(std::lrint(std::min(127.0f, std::max(-127.0f, number(from + 2*i)/float(scale))))));
                }
            }
        }
    });
}
const bool added = (orders().push_back({MIX8, [](const Tensor & t) { return size_t(t.ne[0]/256*t.ne[1]/16)*TILE; }, make, nullptr,
    [](const Tensor & t, const uint8_t *) { return t.type == "BF16" && t.ne[0] == WIDTH && t.ne[1] == 4*GROUPS && t.ne[2] == 1; }}), true);

const Register join({"draft.join", "draft.join.mix8", false, 1, ROWS, false, {{"attn_conv_proj", MIX8}, {"ffn_conv_proj", MIX8}}, {"draft_join", "dt_mix8", "dt_conv", "draft_conv"},
    [](const Chip & c, const core::Layer & l) { static const bool wanted = getenv("CORE_MIX8"); return wanted && c.matrices && l.weights.count("attn_conv_proj"); }, steps(      // until it has proved itself
   [](Encoder & e, const Layer & l, const Places & p, int rows) {
    const uint32_t owes = p.join != Places::FIRST;
    const Span mix = p.mix + size_t(p.turn)*PLACES*4*GROUPS*4, old = p.mix + size_t(1 - p.turn)*PLACES*4*GROUPS*4, normed = p.scratch;
    const Span base = owes ? (*p.before)[p.second ? "attn_conv_base" : "ffn_conv_base"].data : p.stream, own = l[p.second ? "ffn_conv_base" : "attn_conv_base"].data;
    e.step("draft.join", "draft_join", {p.stream, owes ? p.owed : p.stream, old, base, p.norm, p.added, normed}, groups(rows), COLUMNS, owes);
    e.wait();
    e.step("draft.join.mix", "dt_mix8", {l[p.second ? "ffn_conv_proj" : "attn_conv_proj"].data, normed, mix}, groups(4*GROUPS/16), COLUMNS);
    e.wait();
    if (p.input16.buffer) e.step("draft.join.conv", "dt_conv", {normed, mix, own, p.input, p.input16, p.factor, p.sums}, groups(rows), COLUMNS);
    else e.step("draft.join.conv", "draft_conv", {normed, mix, own, p.input}, groups(rows), COLUMNS);
}), 2e-2});

}  // namespace
}  // namespace muse_draft
