// Between two checks, without the processor: choose a token for each row, compare them with the guesses, and say where the next check starts.
// The upper half is Metal and C++ (round.h includes this file), so chip and processor calculate the same.
//
// Sampling uses whole numbers only: their sums do not depend on the order, and no compiler setting can change them. Nobody sorts: each allowed
// token gets its score plus noise of its own, and the largest wins (Gumbel's way; the chances are exactly those of a softmax). The noise depends
// on the seed, the place in the text and the token alone. So an answer with a seed stays the same whatever was guessed and however many rows a
// check had. A draft that adds the same noise to its own scores guesses better.
#ifndef __METAL_VERSION__
#pragma once
#include <cstdint>
#include <cstring>
namespace core {
using uint = uint32_t; using ulong = uint64_t;
struct uint4 { uint x, y, z, w; uint operator[](uint i) const { return (&x)[i]; } };
inline uint mulhi(uint a, uint b) { return uint(ulong(a)*b >> 32); }
inline uint clz(uint a) { return a ? uint(__builtin_clz(a)) : 32; }
template<class T, class F> inline T as_type(F f) { T t; static_assert(sizeof t == sizeof f); memcpy(&t, &f, sizeof t); return t; }
#define ROUND_INLINE inline
#else
#define ROUND_INLINE static inline
#endif

#define ROUND_ONE (1 << 24)             // distances and noise: 24 bits behind the point
#define ROUND_FAR (31u << 24)           // a token this far behind the best one has a chance below 1e-13 of the best one's and is never chosen

// A score as a whole number with the same order. 0 and -0 are equal. INT_MIN: not a number.
ROUND_INLINE int round_order(float score) {
    const int bits = as_type<int>(score);
    if ((bits & 0x7fffffff) > 0x7f800000) return int(0x80000000);
    return bits >= 0 ? bits : -(bits & 0x7fffffff);
}

// A score with 20 bits behind the point, cut off. Exact for scores of at least 8, like FP32 itself. Beyond 2,000 it stays there.
ROUND_INLINE int round_fixed(float score) {
    const uint bits = as_type<uint>(score), most = 2000u << 20;
    const int shift = int(bits >> 23 & 255) - 127 - 23 + 20;
    const uint digits = (bits & 0x7fffff) | 0x800000;
    uint n = shift >= 8 ? most : shift >= 0 ? digits << shift : shift > -24 ? digits >> -shift : 0;
    if (n > most) n = most;
    return bits >> 31 ? -int(n) : int(n);
}

// How far a token is behind the best one after the temperature, in nats. cold: 65,536/temperature.
ROUND_INLINE uint round_behind(int best, int score, uint cold) {
    const ulong far = ulong(uint(best - score))*cold >> 12;
    return far < ROUND_FAR ? uint(far) : ROUND_FAR;
}

// 2^30 * e^-far: a token's share beside the best one's 2^30.
ROUND_INLINE uint round_share(uint far) {
    const ulong bits = ulong(far)*3098164009u;              // in powers of two, 2^31/ln 2. 55 bits behind the point
    const uint whole = uint(bits >> 55);
    if (whole > 30) return 0;
    const uint y = mulhi(uint(bits >> 23), 2977044472u);    // the rest in nats, 2^32*ln 2. 32 bits behind the point
    uint sum = 0x80000000u;
    for (uint k = 10; k; --k) sum = 0x80000000u - mulhi(y, sum)/k;
    return sum >> 1 >> whole;
}

// log2(a), 26 bits behind the point, bit by bit. a > 0
ROUND_INLINE uint round_log2(uint a) {
    const uint zeros = clz(a);
    uint m = a << zeros, log = 31 - zeros;
    for (int i = 0; i < 26; ++i) {
        m = mulhi(m, m);                                    // from [1, 2) to [1, 4), with 30 bits behind the point
        const uint high = m >> 31;
        log = log << 1 | high;
        if (!high) m <<= 1;
    }
    return log;
}

// -ln(-ln(u)) for the random number u = 1 - (r + 1/2)/2^32
ROUND_INLINE int round_noise(uint r) {
    // -ln(u), for small numbers by its series, which keeps all their digits. 33 bits behind the point, rising with r
    ulong e;
    if (r < 1u << 24) { const ulong square = ulong(r)*r >> 32; e = 2*ulong(r) + 1 + square + (square*r >> 31)/3; }
    else {
        const uint rest = 0u - r;                           // 2^32*u + 1/2
        const uint down = rest >> 31 ? (32u << 26) - round_log2(rest) : (33u << 26) - round_log2(2*rest - 1);
        e = ulong(down)*2977044472u >> 25;
    }
    const uint high = uint(e >> 32), up = high ? 32 - clz(high) : 0;
    const uint log = round_log2(uint(e >> up)) + (up << 26);        // log2(-ln(u)) + 33, 26 bits
    const int behind = (33 << 25) - int(log >> 1);          // -log2(-ln(u)), 25 bits
    const ulong size = ulong(uint(behind < 0 ? -behind : behind))*2977044472u >> 33;
    return behind < 0 ? -int(size) : int(size);
}

// Philox 4x32-10 (Salmon and others, 2011): four random numbers from a counter and a key.
ROUND_INLINE uint4 round_random(uint4 c, uint key0, uint key1) {
    for (int i = 0; i < 10; ++i) {
        const uint a = mulhi(0xD2511F53u, c.x), b = 0xD2511F53u*c.x, d = mulhi(0xCD9E8D57u, c.z), e = 0xCD9E8D57u*c.z;
        c = uint4{d ^ c.y ^ key0, e, a ^ c.w ^ key1, b};
        key0 += 0x9E3779B9u; key1 += 0xBB67AE85u;
    }
    return c;
}

// What a token gets in the contest at a place of the text. The largest wins, the lowest number among equals.
ROUND_INLINE int round_luck(uint far, uint token, uint place, uint seed0, uint seed1) {
    return round_noise(round_random(uint4{token >> 2, place, 0, 0}, seed0, seed1)[token & 3]) - int(far);
}

// What an answer wants. The processor writes it before the first round and then leaves it alone, but for `halt`.
struct Wish {
    uint words;             // scores in a row
    uint cold;              // 65,536/temperature, 0: always the best token
    uint share_cold;        // the temperature for top_p: the same as `cold`, or 65,536 to cut before the temperature, as llama.cpp does
    uint top_k;             // 0: all. Tokens as good as the last one stay too
    uint top_p;             // in 1/2^24, 0: all
    uint farthest;          // min_p: -ln(min_p) with 24 bits behind the point, ROUND_FAR - 1: all
    uint seed[2];
    uint ends, end[10]; // tokens that end the answer
    uint halt;              // not 0: nobody wants the answer any more
};
// What goes from round to round.
struct Chain { uint number, left, done, place, next, spare[3]; };      // left: tokens the answer may still get. next: the token before the next guesses
enum RoundDone { ROUND_GOES_ON, ROUND_END, ROUND_LIMIT, ROUND_HALT, ROUND_FAULT };
// What leaves the chip after each round: `kept` new tokens, and the rows from which they were chosen, which are the rows that stay.
struct Record { uint number, kept, done, rows, tokens[16], path[16]; };
struct Pick { int value; uint token; };
struct Cut { int peak; uint limit, prefix, count; ulong share, whole; };        // of a row: best score, last distance that stays, and the search for it
struct Pass { uint shift, width, by_share; };
struct Settle { uint block, bytes; };       // keys and values: tokens in a block, bytes of a token in one stretch of a layer

#define ROUND_CHUNK 16384                   // scores a thread group looks at
#define ROUND_BINS 1024
#define ROUND_NOBODY (-0x7fffffff)          // a token that may not be chosen
#define ROUND_WRONG 0xffffffffu

#ifndef __METAL_VERSION__
}  // namespace core
#else

// The largest value of a thread group, the lowest token among equals.
static inline Pick best_of(Pick mine, threadgroup Pick * parts, uint simd, uint simds, uint lane) {
    const int top = simd_max(mine.value);
    const uint token = simd_min(mine.value == top ? mine.token : ROUND_WRONG);
    if (!lane) parts[simd] = Pick{top, token};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Pick best = parts[0];
    for (uint i = 1; i < simds; ++i) if (parts[i].value > best.value || (parts[i].value == best.value && parts[i].token < best.token)) best = parts[i];
    return best;
}
// at.x: a chunk of row at.y of the chat
#define CHUNK_ARGS uint2 at [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]], uint me [[thread_index_in_threadgroup]], uint2 group [[threads_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]], uint simds [[simdgroups_per_threadgroup]]
#define MINE(token) const uint each_ = ROUND_CHUNK/group.x, from_ = at.x*ROUND_CHUNK + me*each_; \
    for (uint token = from_; token < min(from_ + each_, wish.words); ++token)

kernel void round_best(constant Check & check [[buffer(0)]], device const float * scores [[buffer(1)]], constant Wish & wish [[buffer(2)]], device Pick * picks [[buffer(3)]], CHUNK_ARGS) {
    threadgroup Pick parts[64];
    device const float * line = scores + size_t(check.row + at.y)*wish.words;
    Pick best = {int(0x80000000), ROUND_WRONG};
    uint wrong = 0;
    MINE(token) {
        const int value = round_order(line[token]);
        wrong |= uint(value == int(0x80000000) || value == 0x7f800000);
        if (value > best.value) best = Pick{value, token};
    }
    if (simd_or(wrong)) best = Pick{0x7fffffff, 0};
    best = best_of(best, parts, simd, simds, lane);
    if (!me) picks[(check.row + at.y)*grid.x + at.x] = best;
}

static Pick best_of_row(device const Pick * picks, uint row, uint words) {
    const uint chunks = (words + ROUND_CHUNK - 1)/ROUND_CHUNK;
    Pick best = picks[row*chunks];
    for (uint i = 1; i < chunks; ++i) { const Pick p = picks[row*chunks + i]; if (p.value > best.value) best = p; }
    return best;
}
// A score is no number or has no limit, or no token is possible
static bool is_wrong(Pick best) { return best.value >= 0x7f800000 || best.value <= -0x7f800000; }

kernel void round_top(constant Check & check [[buffer(0)]], device const Pick * picks [[buffer(1)]], constant Wish & wish [[buffer(2)]], device Cut * cuts [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const Pick best = best_of_row(picks, check.row + i, wish.words);
    const float score = as_type<float>(best.value >= 0 ? best.value : int(0x80000000u | uint(-best.value)));
    cuts[check.row + i] = Cut{is_wrong(best) ? int(0x80000000) : round_fixed(score), ROUND_FAR - 1, 0, 0, 0, 0};
}

// How many tokens, and how much share, lie in each part of the distances that are still in question.
kernel void round_bins(constant Check & check [[buffer(0)]], device const float * scores [[buffer(1)]], constant Wish & wish [[buffer(2)]], device const Cut * cuts [[buffer(3)]],
        device atomic_uint * bins [[buffer(4)]], constant Pass & pass [[buffer(30)]], CHUNK_ARGS) {
    threadgroup atomic_uint own[3*ROUND_BINS];
    for (uint i = me; i < 3*ROUND_BINS; i += group.x) atomic_store_explicit(own + i, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float * line = scores + size_t(check.row + at.y)*wish.words;
    const Cut cut = cuts[check.row + at.y];
    const uint above = pass.shift + pass.width;
    if (cut.peak != int(0x80000000)) {
        MINE(token) {
            const int score = round_fixed(line[token]);
            const uint far = round_behind(cut.peak, score, wish.cold);
            if (far > cut.limit || far >> above != cut.prefix >> above) continue;
            const uint bin = 3*(far >> pass.shift & ((1u << pass.width) - 1)), share = round_share(round_behind(cut.peak, score, wish.share_cold));
            atomic_fetch_add_explicit(own + bin, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(own + bin + 1, share & 0x7fff, memory_order_relaxed);
            atomic_fetch_add_explicit(own + bin + 2, share >> 15, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint * all = bins + (check.row + at.y)*6*ROUND_BINS;
    for (uint i = me; i < 3*ROUND_BINS; i += group.x) {
        const uint n = atomic_load_explicit(own + i, memory_order_relaxed);
        if (!n) continue;
        atomic_fetch_add_explicit(all + 2*i, n & 0xffff, memory_order_relaxed);      // the sums of a whole row need more than 32 bits
        atomic_fetch_add_explicit(all + 2*i + 1, n >> 16, memory_order_relaxed);
    }
}

// Finds the part in which the last token that stays lies. Empties the bins.
kernel void round_cut(constant Check & check [[buffer(0)]], constant Wish & wish [[buffer(1)]], device Cut * cuts [[buffer(2)]], device uint * bins [[buffer(3)]], constant Pass & pass [[buffer(30)]],
        uint i_row [[thread_position_in_grid]]) {
    const uint row = check.row + i_row;
    device uint * all = bins + row*6*ROUND_BINS;
    Cut cut = cuts[row];
    const uint number = 1u << pass.width;
    #define ROUND_SUM(i) (ulong(all[2*(i)]) + (ulong(all[2*(i) + 1]) << 16))
    if (pass.shift + pass.width >= 29) {                // the first of the three passes
        cut.prefix = 0; cut.count = 0; cut.share = 0;
        if (pass.by_share) {
            ulong whole = 0;
            for (uint i = 0; i < number; ++i) whole += ROUND_SUM(3*i + 1) + (ROUND_SUM(3*i + 2) << 15);
            cut.whole = (whole >> 24)*wish.top_p + (((whole & 0xffffff)*wish.top_p + 0xffffff) >> 24);      // so much has to stay
        }
    }
    bool found = false;
    for (uint i = 0; i < number; ++i) {
        const uint count = uint(ROUND_SUM(3*i));
        const ulong share = ROUND_SUM(3*i + 1) + (ROUND_SUM(3*i + 2) << 15);
        if (!found) {
            if (count && (pass.by_share ? cut.share + share >= cut.whole : cut.count + count >= wish.top_k)) { found = true; cut.prefix |= i << pass.shift; }
            else { cut.count += count; cut.share += share; }
        }
        for (uint j = 0; j < 6; ++j) all[6*i + j] = 0;
    }
    if (!found) cut.prefix = ROUND_FAR - 1;             // fewer tokens than wanted: all stay, and the next passes find nothing either
    if (!pass.shift) cut.limit = min(cut.limit, cut.prefix);
    cuts[row] = cut;
}

// The winner among the tokens that stay
kernel void round_draw(constant Check & check [[buffer(0)]], device const float * scores [[buffer(1)]], constant Wish & wish [[buffer(2)]], device const Cut * cuts [[buffer(3)]],
        device const Line * lines [[buffer(4)]], device Pick * picks [[buffer(5)]], CHUNK_ARGS) {
    threadgroup Pick parts[64];
    const uint row = check.row + at.y;
    device const float * line = scores + size_t(row)*wish.words;
    const Cut cut = cuts[row];
    const uint limit = min(cut.limit, wish.farthest), place = check.first + lines[row].depth + 1;
    Pick best = {ROUND_NOBODY, ROUND_WRONG};
    if (cut.peak == int(0x80000000)) best = Pick{0x7fffffff, 0};
    else {
        MINE(token) {
            const uint far = round_behind(cut.peak, round_fixed(line[token]), wish.cold);
            if (far > limit) continue;
            const int value = round_luck(far, token, place, wish.seed[0], wish.seed[1]);
            if (value > best.value) best = Pick{value, token};
        }
    }
    best = best_of(best, parts, simd, simds, lane);
    if (!me) picks[row*grid.x + at.x] = best;
}

// One thread for a chat. Follows the guesses that came true, and prepares the chat's next check. A round after the last one (done) only counts.
kernel void round_accept(constant Check & check [[buffer(0)]], device const Line * all_lines [[buffer(1)]], device const Pick * picks [[buffer(2)]], constant Wish & wish [[buffer(3)]],
        device Chain & chain [[buffer(4)]], device Record & record [[buffer(5)]], device Check & next [[buffer(6)]], device Line * next_lines [[buffer(7)]]) {
    device const Line * lines = all_lines + check.row;
    uint kept = 0, done = chain.done;
    if (!done && wish.halt) done = ROUND_HALT;
    for (uint row = 0; !done && row < check.rows;) {
        const Pick best = best_of_row(picks, check.row + row, wish.words);
        if (is_wrong(best) || best.token >= wish.words) { done = ROUND_FAULT; break; }
        const uint token = best.token;
        record.path[kept] = row;
        record.tokens[kept++] = token;
        chain.next = token;
        for (uint i = 0; i < wish.ends; ++i) if (wish.end[i] == token) done = ROUND_END;
        if (!--chain.left && !done) done = ROUND_LIMIT;
        uint child = row + 1;
        while (child < check.rows && (lines[child].parent != row || lines[child].token != token)) ++child;
        row = child;
    }
    chain.done = done; chain.place = check.first + kept; ++chain.number;
    next.stored = check.stored + kept; next.first = check.first + kept; next.kept = kept; next.turn = 1 - check.turn; next.open = 1; next.row = check.row; next.spare = 0;
    next.rows = done ? 0 : 1;                           // whoever guesses adds its rows
    next_lines[check.row] = Line{chain.next, 0, 0, 1};
    record.rows = check.rows; record.kept = kept; record.done = done; record.number = chain.number;
}

// Kept rows of a tree do not lie behind each other. This moves their keys and values together. Row path[i] was calculated for position i behind
// the stored ones, so the numbers stay as they are, and path[i] >= i, so no row moves over one that is still needed.
// at.x: a stretch of a layer, at.y: a layer. check: the one whose rows these are
struct RoundBlock { device uchar * at; };
kernel void round_settle(constant Check & check [[buffer(0)]], device const Record & record [[buffer(1)]], device const RoundBlock * table [[buffer(2)]], constant Settle & s [[buffer(30)]],
        uint2 at [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    const size_t stretch = (size_t(at.y)*grid.x + at.x)*s.block*s.bytes;
    for (uint i = 1; i < record.kept; ++i) {
        const uint from = check.stored + record.path[i], to = check.stored + i;
        if (from == to) continue;
        device const uint * a = (device const uint *) (table[from/s.block].at + stretch + from%s.block*s.bytes);
        device uint * b = (device uint *) (table[to/s.block].at + stretch + to%s.block*s.bytes);
        for (uint j = 0; j < s.bytes/4; ++j) b[j] = a[j];
    }
}
#endif
