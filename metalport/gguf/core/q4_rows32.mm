// q4.rows32: Q4_K weights as the matrix unit's kernels read them, for files in which a block has one scale and one minimum, like Muse's.
//
//   blocks    32 outputs x 256 inputs, 4,224 bytes. Blocks go along the inputs first, then to the next 32 outputs. For each 64 inputs the 32 outputs behind
//             each other, 32 bytes each, as in the file: byte i has input i below and input 32 + i above. Then 32 x (scale, minimum) as FP16: a weight
//             is scale*code - minimum. The minimum is rounded, the scale is exact
//   least     behind all blocks 32 bytes for each, which no fast kernel reads: how to get the file's minimum back. Its factor of 6 bits, and two bits
//             that say which FP16 number beside (rounded minimum)/factor it was
#include "core.h"
#include <atomic>
#include <cmath>
#include <cstring>

namespace core {
namespace {

constexpr size_t BLOCK = 144, CODES = 4096, PLACE = 4224;
struct Head { __fp16 scale, minimum; uint8_t factors[12]; };
static_assert(sizeof(Head) == 16);

int bits(__fp16 v) { uint16_t n; memcpy(&n, &v, 2); return n; }
// Eight times the factor 1 for the scale and eight equal factors for the minimum, as the file writes them.
void write_factors(int factor, uint8_t * to) {
    for (int i = 0; i < 4; ++i) { to[i] = 1; to[4 + i] = uint8_t(factor | (factor >> 4) << 6); to[8 + i] = uint8_t(1 | (factor & 15) << 4); }
}
// False if the block cannot have this order.
bool pair_of(const Head & h, __fp16 * to, uint8_t & least) {
    const int factor = h.factors[4] & 63;
    uint8_t same[12];
    write_factors(factor, same);
    to[0] = h.scale; to[1] = __fp16(float(h.minimum)*factor);
    const int off = factor ? bits(h.minimum) - bits(__fp16(float(to[1])/factor)) : 0;
    least = uint8_t(factor | (off + 1) << 6);
    return !memcmp(same, h.factors, 12) && std::isfinite(float(to[1])) && off >= -1 && off <= 1 && (factor || !bits(h.minimum));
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
    each(t, [&](size_t from, size_t, size_t) { Head h; __fp16 pair[2]; uint8_t least; memcpy(&h, file + from*BLOCK, sizeof h); if (!pair_of(h, pair, least)) good = false; });
    return good;
}
void make(const Chip &, const Tensor & t, const uint8_t * file, uint8_t * to) {
    uint8_t * least = to + blocks(t)*PLACE;
    each(t, [&](size_t from, size_t place, size_t o) {
        Head h;
        memcpy(&h, file + from*BLOCK, sizeof h);
        uint8_t * b = to + place*PLACE;
        pair_of(h, (__fp16 *) (b + CODES) + 2*o, least[place*32 + o]);
        for (size_t c = 0; c < 4; ++c) memcpy(b + c*1024 + o*32, file + from*BLOCK + sizeof h + c*32, 32);
    });
}
void back(const Chip &, const Tensor & t, const uint8_t * from, uint8_t * file) {
    const uint8_t * least = from + blocks(t)*PLACE;
    each(t, [&](size_t to, size_t place, size_t o) {
        const uint8_t * b = from + place*PLACE, rest = least[place*32 + o];
        const __fp16 * pair = (const __fp16 *) (b + CODES) + 2*o;
        const int factor = rest & 63;
        const uint16_t minimum = uint16_t(factor ? bits(__fp16(float(pair[1])/factor)) + (rest >> 6) - 1 : 0);
        Head h;
        h.scale = pair[0]; memcpy(&h.minimum, &minimum, 2); write_factors(factor, h.factors);
        memcpy(file + to*BLOCK, &h, sizeof h);
        for (size_t c = 0; c < 4; ++c) memcpy(file + to*BLOCK + sizeof h + c*32, b + c*1024 + o*32, 32);
    });
}

const bool added = (orders().push_back({"q4.rows32", [](const Tensor & t) { return blocks(t)*(PLACE + 32); }, make, back, fits}), true);

}  // namespace
}  // namespace core
