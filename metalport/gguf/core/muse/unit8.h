// Muse's INT8 products for pieces of a prompt on a matrix unit: what the feed-forward (unit.mm) and the attention (attention.mm) both need. The kernels are in unit8.metal.
#pragma once
#include "../muse.h"
#include <algorithm>

namespace muse {

constexpr int EIGHT = 33;               // rows from which on INT8 is faster than FP16
constexpr int TILES8[] = {48, 64, 96, 128, 192, 256};
// The kernels' tile: the smallest for these rows
inline int tile8(int rows) { for (int t : TILES8) if (t >= rows) return t; return core::PIECE; }
inline MTLSize threads8(int tile) { return MTLSizeMake(tile == 48 ? 96 : 128, 1, 1); }
// All kernels of a way with these products
inline std::vector<std::string> kernels8(std::initializer_list<const char *> products) {
    std::vector<std::string> all = {"muse_eight_sizes", "muse_eight_peaks", "muse_eight_pick", "muse_eight_codes"};
    for (const char * k : products) for (int t : TILES8) all.push_back(k + std::to_string(t));
    return all;
}

// Rows in FP16 as INT8 inputs. `most` columns with the largest values are apart, chosen for each `group` rows.
struct Inputs8 {
    struct Args { int K, most, group, scaled, to; } args;
    Span sizes, classes, bits, list, codes, large, steps;
    // Takes its places from `at` on. group: 256 or 128
    Inputs8(Span & at, int K, int most, int group, bool scaled) : args{K, most, group, scaled, 0} {
        auto place = [&](size_t bytes) { const Span s = at; at = at + (bytes + 255)/256*256; return s; };
        const size_t k = size_t(K), lists = size_t((core::PIECE + group - 1)/group), n = core::PIECE;
        sizes = place(n*4); classes = place(lists*k*2); bits = place(lists*k/8); list = place(lists*size_t(most)*4); codes = place(n*k); large = place(n*size_t(most)*2); steps = place(n*8);
    }
    // factor: of each row, or nil with `scaled` off. normed: the rows all have about the same length, so nobody has to measure it. Waits are inside, but not before or after.
    void make(core::Encoder & e, Span x, Span factor, int rows, bool normed) const {
        const MTLSize one = MTLSizeMake(32, 1, 1); const int lists = (rows + args.group - 1)/args.group;
        auto groups = [](int n, int m = 1) { return MTLSizeMake(size_t(n), size_t(m), 1); };
        if (!normed) { e.step("inputs", "muse_eight_sizes", {x, sizes}, groups(rows), one, args); e.wait(); }
        e.step("inputs", "muse_eight_peaks", {x, normed ? factor : sizes, classes}, groups(args.K/256, lists), one, args); e.wait();
        e.step("inputs", "muse_eight_pick", {classes, bits, list}, groups(lists), one, args); e.wait();
        e.step("inputs", "muse_eight_codes", {x, bits, list, args.scaled ? factor : sizes, codes, large, steps}, groups(rows), one, args);
    }
    // kernel: its name without the tile's size
    void product(core::Encoder & e, const char * name, const char * kernel, Span weights, Span out, int outputs, int rows) const {
        const int tile = std::min(tile8(rows), args.group); Args a = args; a.to = outputs;
        e.step(name, (kernel + std::to_string(tile)).c_str(), {weights, codes, large, steps, list, out}, MTLSizeMake(size_t(outputs)/32, size_t((rows + tile - 1)/tile), 1), threads8(tile), a);
    }
};
}  // namespace muse
