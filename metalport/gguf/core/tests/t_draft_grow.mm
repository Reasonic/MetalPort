// t_draft_grow LATTICES: the draft's tree of grow.metal, compiled for the processor, against DraftDepth::grow on recorded drafts.
// LATTICES: records of  int32 position, guesses n, 16, then n rows of 16 tokens and 16 x 16 pair scores in FP32 (.cache/m4max/lattice.bin).
#include "../muse_draft/grow.h"
#include "../../draft_depth.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 2) return printf("usage: LATTICES\n"), 1;
    std::ifstream f(argv[1], std::ios::binary); const std::string all((std::istreambuf_iterator<char>(f)), {});
    size_t at = 0; int trees = 0, wrong = 0, near = 0, broken = 0;
    while (at + 12 <= all.size()) {
        int32_t h[3]; memcpy(h, all.data() + at, 12); const auto * x = (const float *) (all.data() + at + 12); const int n = h[1]; at += 12 + size_t(n)*272*4;
        if (h[2] != 16 || n > 15 || at > all.size()) return printf("not a file of lattices\n"), 1;
        std::vector<int> ids(16*16, 0); std::vector<float> pairs(16*16*16, 0);
        for (int p = 0; p < n; ++p) { for (int c = 0; c < 16; ++c) ids[size_t((p + 1)*16 + c)] = int(x[p*272 + c]); memcpy(&pairs[size_t(p + 1)*256], x + p*272 + 16, 1024); }
        for (uint32_t rows : {8u, 12u, 16u}) for (uint32_t soften : {0u, 1u}) {
            core::Line lines[16]; const muse_draft::Grow g{rows, uint32_t(n + 1), soften}; const uint32_t got = muse_draft::grow_tree(ids.data(), pairs.data(), 7, g, lines);
            DraftDepth rule; rule.check.assign(18, 1); rule.soften = int(soften);       // every check costs the same, so the tree is always full
            const auto want = rule.grow([&](int depth, int pick) { std::vector<double> p; if (depth >= n) return p; const float * s = &pairs[size_t((depth + 1)*16 + pick)*16]; const double top = *std::max_element(s, s + 16); double sum = 0; for (int i = 0; i < 16; ++i) { p.push_back(std::exp(s[i] - top)); sum += p.back(); } for (auto & v : p) v /= sum; return p; }, int(rows) - 1);
            bool same = got == want.size() + 1 && lines[0].token == 7 && lines[0].sees == 1;
            for (size_t i = 0; same && i < want.size(); ++i) { const auto & l = lines[i + 1]; const uint32_t parent = uint32_t(want[i].parent + 1); same = l.parent == parent && l.depth == uint32_t(want[i].depth + 1) && int(l.token) == ids[size_t((want[i].depth + 1)*16 + want[i].pick)] && l.sees == (lines[parent].sees | 1u << (i + 1)); }
            // whatever was taken: every row sees its parent's rows and itself, and is one deeper
            for (uint32_t r = 1; r < got; ++r) if (const auto & l = lines[r]; l.parent >= r || l.sees != (lines[l.parent].sees | 1u << r) || l.depth != lines[l.parent].depth + 1) { if (!broken++) printf("position %d: row %u is no row of a tree\n", h[0], r); }
            // FP32 against FP64: two open guesses whose chances agree to seven digits may be taken in another order
            if (!same) { double mine = 0, theirs = 0; for (auto & w : want) theirs += w.alive; for (uint32_t r = 1; r < got; ++r) { double a = 1; for (uint32_t k = r; k; k = lines[k].parent) { const uint32_t up = lines[k].parent; int from = 0, to = 0; for (int c = 15; c >= 0; --c) { if (ids[size_t(lines[k].depth*16) + size_t(c)] == int(lines[k].token)) to = c; if (up && ids[size_t(lines[up].depth*16) + size_t(c)] == int(lines[up].token)) from = c; } const float * s = &pairs[size_t(int(lines[k].depth)*16 + from)*16]; const double top = *std::max_element(s, s + 16); double sum = 0; for (int i = 0; i < 16; ++i) sum += std::exp((s[i] - top)/(soften ? 1.15 : 1)); a *= std::exp((s[to] - top)/(soften ? 1.15 : 1))/sum*(soften ? .95 : 1); } mine += a; }
                if (std::abs(mine - theirs) < 1e-5*theirs) ++near; else { if (!wrong) printf("position %d, %d guesses, %u rows, soften %u: %u rows, sum of chances %.6f instead of %zu, %.6f\n", h[0], n, rows, soften, got, mine, want.size() + 1, theirs); ++wrong; } }
            ++trees;
        }
    }
    printf("%d trees, %d with equally good other guesses, %d wrong, %d broken rows\n", trees, near, wrong, broken);
    return wrong || broken || !trees;
}
