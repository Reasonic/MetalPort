// The draft's guesses as a chain, and its length: as many as are worth their time. The upper half is Metal and C++ (chain.h includes this file).
//
// A guess is worth a row if its chance to be kept is more than the tokens that the row's time would bring at this answer's usual speed. The chances are the draft's own, corrected by
// how often guesses as sure as this one were right so far in this answer, in 8 classes (TRUST: the draft's own chance counts as so many guesses). Numbers from DraftDepth in draft_depth.h.
#ifndef __METAL_VERSION__
#pragma once
namespace qwen4_draft {
using uint = uint32_t; using std::exp; using core::Line;
#define device
#define thread
#define constant const
#endif

constant int CHAIN_BEST = 16, CHAIN_ROWS = 8, CHAIN_BINS = 8;
constant float CHAIN_TRUST = 4, CHAIN_KEEP = 0.95f;

struct Learnt {
    float tried[CHAIN_BINS], right[CHAIN_BINS];
    float tokens, time;         // of the last rounds, older ones fade
    uint offered, bins[7];      // guesses of the last check, if they were the draft's, and their classes
    uint rounds, guesses;       // for the report
};
struct ChainRule {
    uint rows;                  // most rows of a check
    uint fixed;                 // 1: always so many
    float ms[CHAIN_ROWS + 1];   // a whole round with 1 to 8 rows
};

static inline int chain_bin(float p) {
    int b = 0;
    b += p >= 0.2f; b += p >= 0.4f; b += p >= 0.6f; b += p >= 0.75f; b += p >= 0.86f; b += p >= 0.94f; b += p >= 0.985f;
    return b;
}
static inline void chain_forget(device Learnt & l) {
    for (int i = 0; i < CHAIN_BINS; ++i) l.tried[i] = l.right[i] = 0;
    l.tokens = l.time = 0; l.offered = l.rounds = l.guesses = 0;
}
// After a check that kept so many tokens. A guess was asked if all before it were right
static inline void chain_learn(device Learnt & l, uint kept, thread const ChainRule & a) {
    if (!l.offered || !kept) return;
    for (uint i = 0; i < l.offered && i < kept; ++i) { l.tried[l.bins[i]] += 1; if (i + 1 < kept) l.right[l.bins[i]] += 1; }
    l.tokens = l.tokens*CHAIN_KEEP + float(kept); l.time = l.time*CHAIN_KEEP + a.ms[l.offered + 1];
    l.offered = 0;
}
// lines[0] is the next token. ids and pairs as in muse_draft.h. Returns the rows
static inline uint chain_lines(device const int * ids, device const float * pairs, device Learnt & l, thread const ChainRule & a, device Line * lines) {
    int token[CHAIN_ROWS], bin[CHAIN_ROWS], pick = 0;
    float sum[CHAIN_ROWS + 1], alive = 1;        // sum[n]: tokens to expect with n guesses
    sum[0] = 1;
    const int most = int(a.rows) < CHAIN_ROWS ? int(a.rows) - 1 : CHAIN_ROWS - 1;
    for (int d = 1; d <= most; ++d) {
        device const float * s = pairs + (d*CHAIN_BEST + pick)*CHAIN_BEST;
        int at = 0;
        for (int i = 1; i < CHAIN_BEST; ++i) if (s[i] > s[at]) at = i;
        float all = 0;
        for (int i = 0; i < CHAIN_BEST; ++i) all += exp(s[i] - s[at]);
        const float p = 1/all;
        pick = at; token[d] = ids[d*CHAIN_BEST + at]; bin[d] = chain_bin(p);
        alive *= (l.right[bin[d]] + CHAIN_TRUST*p)/(l.tried[bin[d]] + CHAIN_TRUST);
        sum[d] = sum[d - 1] + alive;
    }
    float rate = 0;                             // tokens a ms: what this round could reach, or what the last ones did
    for (int n = 0; n <= most; ++n) if (sum[n]/a.ms[n + 1] > rate) rate = sum[n]/a.ms[n + 1];
    const float some = 4*a.ms[1];               // the longer the answer, the less this one round says
    rate = (rate*some + l.tokens)/(some + l.time);
    int count = 0;
    float best = sum[0] - rate*a.ms[1];
    for (int n = 1; n <= most; ++n) { const float v = sum[n] - rate*a.ms[n + 1]; if (v > best) { best = v; count = n; } }
    if (a.fixed) count = most;
    for (int r = 1; r < int(a.rows); ++r) {
        Line w;
        w.token = r <= count ? uint(token[r]) : lines[0].token; w.depth = r <= count ? uint(r) : 0; w.parent = r <= count ? uint(r - 1) : uint(r); w.sees = r <= count ? (2u << r) - 1 : 1u << r;
        lines[r] = w;
    }
    for (int i = 0; i < count; ++i) l.bins[i] = uint(bin[i + 1]);
    l.offered = uint(count); ++l.rounds; l.guesses += uint(count);
    return uint(count) + 1;
}

#ifndef __METAL_VERSION__
#undef device
#undef thread
#undef constant
}
#else
// One thread each. qdraft_learn runs in every round, also in one whose guesses are copied, and before the gate
kernel void qdraft_learn(constant Check & next [[buffer(0)]], device Learnt & l [[buffer(1)]], constant ChainRule & a [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    if (i) return;
    const ChainRule mine = a;
    chain_learn(l, next.kept, mine);
}
kernel void qdraft_chain(device const int * ids [[buffer(1)]], device const float * pairs [[buffer(2)]], device Line * lines [[buffer(3)]], device Check & next [[buffer(4)]], device Learnt & l [[buffer(5)]],
        constant ChainRule & a [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    if (i || next.rows != 1) return;
    const ChainRule mine = a;
    next.rows = chain_lines(ids, pairs, l, mine, lines);
}
#endif
