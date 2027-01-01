// q4.rows32: Q4_K weights as the matrix unit's kernels read them, for files in which a block has one scale and one minimum, like Muse's.
//
//   blocks    32 outputs x 256 inputs, 4,224 bytes. Blocks go along the inputs first, then to the next 32 outputs. For each 64 inputs the 32 outputs behind
//             each other, 32 bytes each, as in the file: byte i has input i below and input 32 + i above. Then 32 x (scale, rest) as FP16: a weight
//             is scale*(code - 7.5) + rest, with rest = 7.5*scale - minimum. The scale is exact, the rest is rounded. It is small, as the minimum is near
//             7.5 scales, so its rounding hardly counts: gap's idea, calculated 2.3e-4 of a row instead of 2.1e-3 with the minimum itself
// Nothing else is kept, so the file's minimum doesn't come back from here to the last bit. validation/gguf/core/t_core_rows32.mm compares every code, scale and
// rest with the file.
#include "core.h"
#include <atomic>
#include <cmath>
#include <cstring>

namespace core {
namespace {

constexpr size_t BLOCK = 144, CODES = 4096, PLACE = 4224;
struct Head { __fp16 scale, minimum; uint8_t factors[12]; };
static_assert(sizeof(Head) == 16);

// Scale and rest of a block. False if it has more than one scale or minimum, or if its scale has a factor other than 1.
bool pair_of(const Head & h, __fp16 * to) {
    const int factor = h.factors[4] & 63;
    uint8_t same[12];           // eight times the factor 1 for the scale and eight equal factors for the minimum, as the file writes them
    for (int i = 0; i < 4; ++i) { same[i] = 1; same[4 + i] = uint8_t(factor | (factor >> 4) << 6); same[8 + i] = uint8_t(1 | (factor & 15) << 4); }
    to[0] = h.scale; to[1] = __fp16(7.5f*float(h.scale) - float(h.minimum)*factor);
    return !memcmp(same, h.factors, 12) && std::isfinite(float(to[1]));
}

size_t blocks(const Tensor & t) { return size_t(t.ne[0]/256)*size_t(t.ne[1]*t.ne[2]/32); }
// Calls f(block of the file, place of 32 outputs, output in it), on all cores.
template<class F> void each(const Tensor & t, F f) {
    const size_t along = size_t(t.ne[0]/256);
    const F * work = &f;
    dispatch_apply(size_t(t.ne[1]*t.ne[2]/32), DISPATCH_APPLY_AUTO, ^(size_t m) {
        for (size_t b = 0; b < along; ++b) for (size_t o = 0; o < 32; ++o) (*work)((m*32 + o)*along + b, m*along + b, o);
    });
}
bool fits(const Tensor & t, const uint8_t * file) {
    if (t.type != "Q4_K" || t.ne[0] % 256 || t.ne[1]*t.ne[2] % 32) return false;
    std::atomic<bool> good{true};
    each(t, [&](size_t from, size_t, size_t) { Head h; __fp16 pair[2]; memcpy(&h, file + from*BLOCK, sizeof h); if (!pair_of(h, pair)) good = false; });
    return good;
}
void make(const Chip &, const Tensor & t, const uint8_t * file, uint8_t * to) {
    each(t, [&](size_t from, size_t place, size_t o) {
        Head h;
        memcpy(&h, file + from*BLOCK, sizeof h);
        uint8_t * b = to + place*PLACE;
        pair_of(h, (__fp16 *) (b + CODES) + 2*o);
        for (size_t c = 0; c < 4; ++c) memcpy(b + c*1024 + o*32, file + from*BLOCK + sizeof h + c*32, 32);
    });
}

const bool added = (orders().push_back({"q4.rows32", [](const Tensor & t) { return blocks(t)*PLACE; }, make, nullptr, fits}), true);

}  // namespace
}  // namespace core
