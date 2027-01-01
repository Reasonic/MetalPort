// Guesses from the text before the answer, for answers that copy: a file with small changes, a list from the question. Runs behind the choice of tokens.
//
// If the last 28 or more tokens also stand before the answer, the tokens that follow there are the next check's guesses, a chain, and draft_grow leaves them alone. The rule is
// that of repeated_text.h, with one difference: a check has the same number of rows anyway, so a first copy is as long as any other.
// The upper half is Metal and C++ (copy.h includes this file), so that the processor can test it.
#ifndef __METAL_VERSION__
namespace muse_draft {
using uint = uint32_t; using core::Line;
#define device
#define constant const
#endif

constant uint COPY_MATCH = 28, COPY_LONGEST = 128, COPY_EASY = 8;       // tokens that must be the same. No longer match is looked for. Tokens a drafted check has to keep before a first copy

// What a chat keeps: this, then the token of every position of its text.
struct Copy {
    uint prompt;            // tokens up to the answer's first one, which counts too. 0: never copy
    uint easy;              // the last check went well
    uint offered;           // guesses of the last copy. 0: it was none
    uint copies, guesses, kept;     // for the report
    uint spare[2];
};

// How many tokens up to place i are the same as up to the last one. 0: fewer than COPY_MATCH
static inline uint copy_same(device const uint * text, uint i, uint last) {
    if (text[i] != text[last] || text[i - COPY_MATCH + 1] != text[last - COPY_MATCH + 1]) return 0;
    uint same = 1;
    while (same < COPY_LONGEST && same <= i && text[i - same] == text[last - same]) ++same;
    return same < COPY_MATCH ? 0 : same;
}
// After a check that kept so many tokens
static inline void copy_learn(device Copy & c, uint tokens) {
    if (c.offered) { c.kept += tokens - 1; c.easy = 2*(tokens - 1) >= c.offered; }
    else c.easy = tokens >= COPY_EASY;
    c.offered = 0;
}
// at: the place behind the best match, 0 if there is none. lines[0] is the next token. Returns the rows of the next check, 1 if nothing is copied
static inline uint copy_lines(device Copy & c, device const uint * text, uint at, uint rows, uint control, device Line * lines) {
    uint count = 0;
    if (at) while (count + 1 < rows && at + count < c.prompt && text[at + count] < control) ++count;
    if (!count || count < (rows < COPY_EASY ? rows : COPY_EASY) - 1) return 1;          // the draft guesses at least as many
    for (uint r = 1; r < rows; ++r) {
        Line l;
        l.token = r <= count ? text[at + r - 1] : lines[0].token; l.depth = r <= count ? r : 0; l.parent = r <= count ? r - 1 : r; l.sees = r <= count ? (2u << r) - 1 : 1u << r;
        lines[r] = l;
    }
    c.offered = count; ++c.copies; c.guesses += count;
    return count + 1;
}

#ifndef __METAL_VERSION__
#undef device
#undef constant
}
#else
// One thread group. Buffer 0 is the next Check: its `first` is the place of the last token. tokens: those that the check before kept (of its Record)
struct CopyUse { uint rows, control; };         // rows a check has, and the first control token: a copy ends there
kernel void draft_copy(device Check & next [[buffer(1)]], device const uint * tokens [[buffer(2)]], device Line * lines [[buffer(3)]], device Copy & c [[buffer(4)]], device uint * text [[buffer(5)]], constant CopyUse & a [[buffer(30)]],
        uint me [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup uint2 part[64];
    const uint last = next.first, kept = next.kept;
    for (uint i = me; i < kept; i += threads) text[last + 1 - kept + i] = tokens[i];
    if (me == 0 && kept) copy_learn(c, kept);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (next.rows == 0 || !c.easy || !c.prompt || last < COPY_MATCH) return;
    uint2 best = 0;                             // length, place
    const uint end = min(last, c.prompt);
    for (uint i = COPY_MATCH - 1 + me; i < end; i += threads) { const uint same = copy_same(text, i, last); if (same && same >= best.x) best = uint2(same, i); }
    const uint top = simd_max(best.x), at = simd_max(best.x == top ? best.y : 0);           // of equal ones the newest
    if (lane == 0) part[sg] = uint2(top, at);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me) return;
    for (uint s = 0; s < sgs; ++s) if (part[s].x > best.x || (part[s].x == best.x && part[s].y > best.y)) best = part[s];
    next.rows = copy_lines(c, text, best.x ? best.y + 1 : 0, a.rows, a.control, lines);
}
#endif
