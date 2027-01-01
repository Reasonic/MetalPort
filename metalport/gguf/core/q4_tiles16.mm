// q4.tiles16: Q4_K weights in the order in which chips without a matrix unit multiply them, for files in which a block has one scale and one
// minimum, like Muse's. A Q4_K block has room for eight of each: 144 bytes for 256 weights, here 133, and kernels read 132 of them.
//
//   codes     a tile is 16 outputs x 256 inputs, 2,048 bytes: for each 64 inputs 32 lanes x 16 bytes. Tiles go along the inputs first, then to the next 16 outputs
//   pairs     for each tile 16 x (scale, rest) as FP16: a weight is scale*code - minimum, and rest = 7.5*scale - minimum. The scale is exact, the rest is
//             rounded. In Muse it is small, so its rounding costs a tenth of what rounding the minimum itself does (gap's idea)
//   least     for each tile 16 bytes that no fast kernel reads: how to get the file's minimum back. It is a factor of 6 bits and an FP16 number, and
//             the byte has the factor and two bits that say which FP16 number beside (7.5*scale - rest)/factor it was: 0, 1, 2 for the one below, itself and
//             the one above. 3: it stands in the list
//   list      at the very end, room for 1,024 blocks with their minimum (qwen-m5's idea). In Muse about one block in a million needs it: its minimum is so
//             much smaller than 7.5 scales that the rounded rest doesn't say enough about it
// q4.tiles16.oneway ends behind the pairs, so the file's bytes don't come back. It is for tables that we made ourselves, like the draft's small one, where far more blocks would
// need the list. Kernels read both in the same way.
// Why tiles: one SIMD group reads a tile in one stretch. M4 Max with 32 cores, 8 rows, 1 January 2027: a product of 6656 x 19968 takes 196 us, in the file's order with
// the same arithmetic 211, and only reading 181. All products of a check of Muse: 39.6 ms instead of 42.5 (calculated from single products). With 1 row and with 16 no
// order matters. 8, 32 or 64 outputs together and the pairs inside the tiles were not better.
#include "core.h"
#include <arm_neon.h>
#include <atomic>
#include <cmath>
#include <cstring>

namespace core {
namespace {

constexpr size_t BLOCK = 144, TILE = 2048, PAIRS = 64, LEAST = 16, LIST = 1024;
struct Head { __fp16 scale, minimum; uint8_t factors[12]; };
static_assert(sizeof(Head) == 16);
struct Rare { uint32_t block; uint16_t minimum, used; };        // block: its number in the file

struct Places16 {       // in bytes
    size_t blocks, tiles, pairs, least, list, all;
    explicit Places16(const Tensor & t) : blocks(size_t(t.ne[0])/256), tiles(blocks*size_t(t.ne[1]*t.ne[2])/16), pairs(tiles*TILE), least(pairs + tiles*PAIRS),
        list(least + tiles*LEAST), all(list + LIST*sizeof(Rare)) {}
};
int lane_of(int m, int n) { return ((m & 3) << 1) | ((m & 4) << 2) | ((n >> 1) & 1) | ((n & 4) << 1); }

// Eight times the factor 1 for the scale and eight equal factors for the minimum, as the file writes them.
void write_factors(int factor, uint8_t * to) {
    for (int i = 0; i < 4; ++i) { to[i] = 1; to[4 + i] = uint8_t(factor | (factor >> 4) << 6); to[8 + i] = uint8_t(1 | (factor & 15) << 4); }
}
int bits(__fp16 v) { uint16_t n; memcpy(&n, &v, 2); return n; }

double minimum_of(const __fp16 * pair) { return 7.5*double(pair[0]) - double(pair[1]); }
// Scale and rest of a block, and the byte that gives the minimum back. False if it cannot have this order.
bool pair_of(const Head & h, __fp16 * to, uint8_t & least) {
    const int factor = h.factors[4] & 63;
    uint8_t same[12];
    write_factors(factor, same);
    to[0] = h.scale;
    to[1] = __fp16(7.5*double(h.scale) - double(h.minimum)*factor);
    const int off = factor ? bits(h.minimum) - bits(__fp16(minimum_of(to)/factor)) : 0;
    least = uint8_t(factor | (off < -1 || off > 1 ? 3 : off + 1) << 6);
    return !memcmp(same, h.factors, 12) && std::isfinite(float(to[1])) && (factor || !bits(h.minimum));
}
Head head_of(const __fp16 * pair, uint8_t least) {
    Head h;
    const int factor = least & 63;
    const uint16_t v = uint16_t(factor ? bits(__fp16(minimum_of(pair)/factor)) + (least >> 6) - 1 : 0);
    h.scale = pair[0];
    memcpy(&h.minimum, &v, 2);
    write_factors(factor, h.factors);
    return h;
}

// The 64 codes of one row that lie together in the file: byte i has input i below and input 32 + i above. In a tile: eight words, for each half the
// inputs 0 to 7, 8 to 15 and so on, one input after the other.
inline void spread(const uint8_t * from, uint32_t * words) {
    const uint8x16x2_t v = vld2q_u8(from);                      // even bytes, odd bytes
    vst1q_u8((uint8_t *) words, vsliq_n_u8(v.val[0], v.val[1], 4));         // the lower halves of both
    vst1q_u8((uint8_t *) (words + 4), vsriq_n_u8(v.val[1], v.val[0], 4));   // the upper halves
}
inline void gather(const uint32_t * words, uint8_t * to) {
    const uint8x16_t low = vld1q_u8((const uint8_t *) words), high = vld1q_u8((const uint8_t *) (words + 4));
    vst2q_u8(to, (uint8x16x2_t{{vsliq_n_u8(low, high, 4), vsriq_n_u8(high, low, 4)}}));
}

// Calls f(the row's bytes in the file, the tile's bytes, row%16, number of the tile) for every block of 256, on all cores.
template<class F> void each(const Tensor & t, F f) {
    const Places16 p(t);
    const size_t outputs = size_t(t.ne[1]*t.ne[2]);
    const F * work = &f;
    dispatch_apply(outputs/16, DISPATCH_APPLY_AUTO, ^(size_t m) {
        for (size_t b = 0; b < p.blocks; ++b) for (size_t r = 0; r < 16; ++r) (*work)(((m*16 + r)*p.blocks + b)*BLOCK, m*p.blocks + b, int(r));
    });
}

template<bool BACK> bool fits(const Tensor & t, const uint8_t * file) {
    if (t.type != "Q4_K" || t.ne[0] % 256 || t.ne[1]*t.ne[2] % 16) return false;
    std::atomic<bool> good{true};
    std::atomic<size_t> rare{0};
    each(t, [&](size_t from, size_t, int) {
        Head h;
        __fp16 pair[2];
        uint8_t least;
        memcpy(&h, file + from, sizeof h);
        if (!pair_of(h, pair, least)) good = false;
        if (least >> 6 == 3) ++rare;            // only then: all cores counting at every block makes this 100 times slower
    });
    return good && (!BACK || rare <= LIST);
}
template<bool BACK> void make(const Chip &, const Tensor & t, const uint8_t * file, uint8_t * to) {
    const Places16 p(t);
    Rare * list = (Rare *) (to + p.list);
    if (BACK) memset(list, 0, LIST*sizeof(Rare));
    std::atomic<size_t> rare{0};
    each(t, [&](size_t from, size_t tile, int r) {
        Head h;
        memcpy(&h, file + from, sizeof h);
        uint8_t least;
        pair_of(h, (__fp16 *) (to + p.pairs + tile*PAIRS) + 2*r, least);
        if (BACK) to[p.least + tile*LEAST + size_t(r)] = least;
        if (BACK && least >> 6 == 3) { const size_t n = rare++; if (n < LIST) list[n] = {uint32_t(from/BLOCK), uint16_t(bits(h.minimum)), 1}; }
        for (int c = 0; c < 4; ++c) {
            uint32_t words[8];
            spread(file + from + 16 + 32*c, words);
            uint32_t * lanes = (uint32_t *) (to + tile*TILE) + c*128;
            for (int i = 0; i < 4; ++i) { uint32_t * mine = lanes + 4*lane_of(r%8, 2*i) + r/8*2; mine[0] = words[i]; mine[1] = words[4 + i]; }
        }
    });
}
void back(const Chip &, const Tensor & t, const uint8_t * from, uint8_t * file) {
    const Places16 p(t);
    const Rare * list = (const Rare *) (from + p.list);
    each(t, [&](size_t to, size_t tile, int r) {
        const uint8_t least = from[p.least + tile*LEAST + size_t(r)];
        Head h = head_of((const __fp16 *) (from + p.pairs + tile*PAIRS) + 2*r, least);
        if (least >> 6 == 3) for (size_t i = 0; i < LIST && list[i].used; ++i) if (list[i].block == to/BLOCK) memcpy(&h.minimum, &list[i].minimum, 2);
        memcpy(file + to, &h, sizeof h);
        for (int c = 0; c < 4; ++c) {
            uint32_t words[8];
            const uint32_t * lanes = (const uint32_t *) (from + tile*TILE) + c*128;
            for (int i = 0; i < 4; ++i) { const uint32_t * mine = lanes + 4*lane_of(r%8, 2*i) + r/8*2; words[i] = mine[0]; words[4 + i] = mine[1]; }
            gather(words, file + to + 16 + 32*c);
        }
    });
}

const bool added = (orders().push_back({"q4.tiles16", [](const Tensor & t) { return Places16(t).all; }, make<true>, back, fits<true>}),
    orders().push_back({"q4.tiles16.oneway", [](const Tensor & t) { return Places16(t).least; }, make<false>, nullptr, fits<false>}), true);

}  // namespace
}  // namespace core
