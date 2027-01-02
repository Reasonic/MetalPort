// Between two checks, without the processor: choose a token for each row, compare them with the guesses, and say where the next check starts.
// The upper half is Metal and C++ (round.h includes this file), so chip and processor calculate the same.
//
// Sampling uses whole numbers only: their sums do not depend on the order, and no compiler setting can change them. Nobody sorts: each allowed
// token gets its score plus noise of its own, and the largest wins (Gumbel's way; the chances are exactly those of a softmax). The noise depends
// on the seed, the place in the text and the token alone. So an answer with a seed stays the same whatever was guessed and however many rows a
// check had. A draft that adds the same noise to its own scores guesses better.
#ifndef __METAL_VERSION__
#pragma once
#endif
#include "round_numbers.metalh"
#ifndef __METAL_VERSION__
namespace core {
#endif

// What an answer wants. The processor writes it before the first round and then leaves it alone, but for `halt`.
struct Wish {
    uint words;             // scores in a row
    uint cold;              // 65,536/temperature, 0: always the best token. The filters come first and don't see it, as in llama.cpp: top_k, top_p, min_p
    uint top_k;             // 0: all. Tokens as good as the last one stay too
    uint top_p;             // in 1/2^24, 0: all
    uint farthest;          // min_p: -ln(min_p) as a gap, ROUND_GAPS: all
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
struct Cut { int peak; uint limit, prefix, count; ulong share, whole; };        // of a row: best score, last gap that stays, and the search for it
struct Pass { uint shift, width, by_share; };
struct Settle { uint block, bytes; };       // keys and values: tokens in a block, bytes of a token in one stretch of a layer
// Attention takes the stored tokens in groups, and multiplies all of a group, those that a row doesn't see with the weight 0. Of the last group nobody may have written the rest yet, and what lies there can be anything: 0 times no
// number, or times one without a limit, is no number. So it gets zeros, before the first step that writes or reads there. share: bytes from one layer to the next. group: tokens
enum BlankWhat {
    BLANK_BEHIND,                           // behind the check's rows
    BLANK_ALL,                              // and these rows themselves: of a piece that attention takes in sets, a set can see rows of the next one that are not written yet
    BLANK_STORED,                           // behind the stored tokens, for a draft, which keeps only these
    BLANK_FRONT                             // in front of token `from`, if it is one of the check's: a draft leaves out the beginning of a long prompt
};
struct Blank { uint block, bytes, share, group, what, from; };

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
    cuts[check.row + i] = Cut{is_wrong(best) ? int(0x80000000) : round_fixed(score), ROUND_GAPS, 0, 0, 0, 0};
}

// How many tokens, and how much share, lie in each part of the gaps that are still in question.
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
            const uint gap = round_gap(cut.peak, round_fixed(line[token]));
            if (gap > cut.limit || gap >> above != cut.prefix >> above) continue;
            const uint bin = 3*(gap >> pass.shift & ((1u << pass.width) - 1)), share = round_share(round_behind(gap, 65536));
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
    if (pass.shift + pass.width >= 30) {                // the first of the three passes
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
    if (!found) cut.prefix = ROUND_GAPS - 1;            // fewer tokens than wanted: all stay, and the next passes find nothing either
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
            const uint gap = round_gap(cut.peak, round_fixed(line[token])), far = round_behind(gap, wish.cold);
            if (gap > limit || far == ROUND_FAR || round_never(line[token])) continue;
            const int value = round_luck(far, token, place, wish.seed[0], wish.seed[1]);
            if (value > best.value) best = Pick{value, token};
        }
    }
    best = best_of(best, parts, simd, simds, lane);
    if (!me) picks[row*grid.x + at.x] = best;
}

// Opens the steps of a round's check if an answer in it still goes on: a chat whose answer is over has no rows. Otherwise they get no groups, and the round only counts. A step of one chat alone
// (whose: 1 + chat) only opens if that chat goes on, so states of a finished answer stay as they are. One thread for a step
kernel void round_gate(constant Check * checks [[buffer(0)]], device const packed_uint3 * wanted [[buffer(1)]], device packed_uint3 * real [[buffer(2)]], device const uint * whose [[buffer(3)]],
        constant uint & chats [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    const uint own = min(whose[i], chats);              // places that no step has used may hold anything
    bool open = own && checks[own].rows;
    for (uint c = 1; !own && c <= chats; ++c) open = open || checks[c].rows;
    real[i] = open ? uint3(wanted[i]) : uint3(0);
}

// In the middle of a prompt's piece: opens the steps up to the next such place, unless the processor has put up the stop sign for this place, or a place before was closed. The sign lies in a line of
// its own that nothing of this submission has read before, so the chip has no old copy of it. One group, and its first thread looks for all.
kernel void piece_gate(device const atomic_uint * sign [[buffer(1)]], device uint * open [[buffer(2)]], device const packed_uint3 * wanted [[buffer(3)]], device packed_uint3 * real [[buffer(4)]],
        constant uint & place [[buffer(30)]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup uint go;
    if (i == 0) { go = !atomic_load_explicit(sign, memory_order_relaxed) && (place == 0 || open[place - 1]); open[place] = go; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    real[i] = go ? uint3(wanted[i]) : uint3(0);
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

// The zeros of Blank for one chat. Groups: stretches of a layer, one behind the other, x layers. 32 threads each
kernel void round_blank(constant Check & check [[buffer(0)]], device const RoundBlock * table [[buffer(1)]], constant Blank & b [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (!check.rows) return;                            // this answer is over
    const uint last = check.stored + check.rows;
    uint token = b.what == BLANK_BEHIND ? last : check.stored, end = ((b.what == BLANK_STORED ? check.stored : last) + b.group - 1)/b.group*b.group;
    if (b.what == BLANK_FRONT) {
        if (b.from < check.stored || b.from >= last) return;
        token = b.from/b.group*b.group; end = b.from;
    }
    const size_t stretch = size_t(at.y)*b.share + size_t(at.x)*b.block*b.bytes;
    for (; token < end; ++token) {
        device uint2 * to = (device uint2 *) (table[token/b.block].at + stretch + token%b.block*b.bytes);
        for (uint i = lane; i < b.bytes/8; i += 32) to[i] = 0;
    }
}

// As round_settle, for whatever a model keeps row by row outside of the blocks, such as the open rows of a state. Groups: entries of the list x parts of a row, 32 threads each
struct RoundRows { device uint4 * at; ulong bytes; };       // address of the check's row 0, and bytes of a row: a multiple of 16 times the parts
kernel void round_settle_rows(device const Record & record [[buffer(1)]], device const RoundRows * list [[buffer(2)]], uint2 at [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    const uint row = list[at.x].bytes/16, part = row/grid.y;
    for (uint i = 1; i < record.kept; ++i) {
        const uint from = record.path[i];
        if (from != i) for (uint j = at.y*part + lane; j < (at.y + 1)*part; j += 32) list[at.x].at[i*row + j] = list[at.x].at[from*row + j];
    }
}
#endif
