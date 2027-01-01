// The draft's guesses as rows of the next check: a tree that takes the most likely open guess again and again, and adds the best followers of each one it takes.
// A sure passage gives a chain, an unsure one more branches. The upper half is Metal and C++ (grow.h includes this file), so chip and processor choose alike.
// The rule and its numbers are those of DraftDepth::grow in draft_depth.h.
#ifndef __METAL_VERSION__
namespace muse_draft {
using uint = uint32_t; using std::exp; using core::Line;
#define device
#define thread
#define constant const
#endif

constant int GROW_BEST = 16, GROW_BRANCHES = 4, GROW_ROWS = 32;      // candidates of a place, most followers of a guess, most rows
constant float GROW_SOFT = 1.15f, GROW_SLIP = 0.05f;

struct Grow {
    uint rows;              // rows the next check should have, the next token included
    uint places;            // of the pass
    uint soften;            // 1: the draft's chances are flattened a little, because it is too sure of itself. Pays where every check is full, so on the M5
};
struct Open { float chance; int parent, depth, pick; };

// The best followers of one candidate: which ones, and their chances. Equal ones in the order of the candidates.
static inline void grow_followers(device const float * scores, bool soften, thread int * who, thread float * chance) {
    float top = scores[0], sum = 0;
    for (int i = 1; i < GROW_BEST; ++i) if (scores[i] > top) top = scores[i];
    float p[16];
    for (int i = 0; i < GROW_BEST; ++i) { p[i] = exp((scores[i] - top)/(soften ? GROW_SOFT : 1.0f)); sum += p[i]; }
    for (int n = 0; n < GROW_BRANCHES; ++n) {
        int at = 0;
        for (int i = 1; i < GROW_BEST; ++i) if (p[i] > p[at]) at = i;
        who[n] = at; chance[n] = p[at]/sum*(soften ? 1 - GROW_SLIP : 1.0f);
        p[at] = -1;
    }
}

// lines[0] is the next token. Returns the number of rows, and rows behind them that no answer can reach. ids and pairs as in muse_draft.h
static inline uint grow_tree(device const int * ids, device const float * pairs, int next, thread const Grow & a, device Line * lines) {
    Open open[GROW_ROWS*GROW_BRANCHES];
    int token[GROW_ROWS], depth[GROW_ROWS], parent[GROW_ROWS], number = 0, waiting = 0, last = -1, pick = 0, deep = 0;      // guesses in the order in which they are taken
    float chance = 1;
    while (true) {
        if (deep + 1 < int(a.places)) {
            int who[4]; float p[4];
            grow_followers(pairs + ((deep + 1)*GROW_BEST + pick)*GROW_BEST, a.soften != 0, who, p);
            for (int n = 0; n < GROW_BRANCHES; ++n) if (p[n] > 0) { Open o; o.chance = chance*p[n]; o.parent = last; o.depth = deep + 1; o.pick = who[n]; open[waiting++] = o; }
        }
        if (number + 1 >= int(a.rows)) break;
        int best = -1;
        for (int i = 0; i < waiting; ++i) if (open[i].chance > 0 && (best < 0 || open[i].chance > open[best].chance)) best = i;
        if (best < 0) break;
        const Open o = open[best];
        open[best].chance = -1;
        token[number] = ids[o.depth*GROW_BEST + o.pick]; depth[number] = o.depth; parent[number] = o.parent;
        last = number++; pick = o.pick; deep = o.depth; chance = o.chance;
    }
    // rows by depth, those of one depth as they were taken
    int at[GROW_ROWS];
    uint row = 1;
    { Line l; l.token = uint(next); l.depth = 0; l.parent = 0; l.sees = 1; lines[0] = l; }
    for (int d = 1; d < int(a.places); ++d) for (int i = 0; i < number; ++i) if (depth[i] == d) {
        const uint from = parent[i] < 0 ? 0 : uint(at[parent[i]]);
        Line l; l.token = uint(token[i]); l.depth = uint(d); l.parent = from; l.sees = lines[from].sees | 1u << row;
        lines[row] = l; at[i] = int(row++);
    }
    for (uint r = row; r < a.rows; ++r) { Line l; l.token = uint(next); l.depth = 0; l.parent = r; l.sees = 1u << r; lines[r] = l; }
    return row;
}

#ifndef __METAL_VERSION__
#undef device
#undef thread
#undef constant
}
#else
// One thread. lines: the chat's own, the first one is there. `rows` of the next check is 0 if the answer is over, and more than 1 if its guesses were copied
kernel void draft_grow(device const int * ids [[buffer(1)]], device const float * pairs [[buffer(2)]], device Line * lines [[buffer(3)]], device Check & next [[buffer(4)]],
        constant Grow & a [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    if (i || next.rows != 1) return;
    const Grow mine = a;
    next.rows = grow_tree(ids, pairs, int(lines[0].token), mine, lines);
}
#endif
