// Qwen4's delta net for pieces of a prompt, what lies between its two products (piece.h): a chain of rows of one chat, and all of them go into the state. What it calculates is in qwen4_plain.metal.
// Nothing here knows how many rows there are, that is in Check. They stay in scratch. Only the state and the front of the window are the chat's.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
constant int HEAD = 128, KEYS = 16, VALUES = 32, CHANNELS = 8192, PRODUCTS = CHANNELS + VALUES*HEAD, WINDOW = 3, ROWS = 16, SET = 8, FOURS = HEAD/4;
constant float EPS = 1e-6f;
#include "qwen4/tiles.metalh"

// A lane's four channels of row t, which is negative before the piece
inline float4 channels(device const float4 * products, device const float4 * old, int kept, int t, int column) { return t < 0 ? old[(kept + WINDOW + t)*CHANNELS/4 + column] : products[t*PRODUCTS/4 + column]; }
// q, k and v: convolution along the chain, SiLU, and length 1 for q and k. Groups: 64 heads x sets of SET rows
kernel void delta_piece_heads(constant Check & c [[buffer(0)]], device const float4 * products [[buffer(1)]], device const float4 * old [[buffer(2)]], device float4 * window [[buffer(3)]], device const float4 * filter [[buffer(4)]],
        device float4 * queries [[buffer(5)]], device float4 * keys [[buffer(6)]], device float4 * values [[buffer(7)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int head = at.x, column = head*FOURS + lane, first = at.y*SET, end = min(first + SET, int(c.rows));
    const float4x4 taps = transpose(float4x4(filter[column*4], filter[column*4 + 1], filter[column*4 + 2], filter[column*4 + 3]));
    float4 a = channels(products, old, c.kept, first - 3, column), b = channels(products, old, c.kept, first - 2, column), d = channels(products, old, c.kept, first - 1, column);
    for (int t = first; t < end; ++t) {
        const float4 now = channels(products, old, c.kept, t, column);
        float4 r = taps[0]*a + taps[1]*b + taps[2]*d + taps[3]*now;
        r = r/(1 + exp(-r));
        if (head < 2*KEYS) r *= 1/sqrt(simd_sum(dot(r, r)) + EPS);
        if (head < KEYS) queries[(t*KEYS + head)*FOURS + lane] = r;
        else if (head < 2*KEYS) keys[(t*KEYS + head - KEYS)*FOURS + lane] = r;
        else values[(t*VALUES + head - 2*KEYS)*FOURS + lane] = r;
        a = b; b = d; d = now;
    }
    // delta_piece_blocks takes whole sets
    for (int t = end; t < first + SET; ++t) {
        if (head < KEYS) queries[(t*KEYS + head)*FOURS + lane] = 0;
        else if (head < 2*KEYS) keys[(t*KEYS + head - KEYS)*FOURS + lane] = 0;
        else values[(t*VALUES + head - 2*KEYS)*FOURS + lane] = 0;
    }
    if (at.y == 0) EVERY (int j = 0; j < WINDOW; ++j) window[j*CHANNELS/4 + column] = channels(products, old, c.kept, int(c.rows) + j - WINDOW, column);       // the next check's older rows
}
// Decay (as it multiplies the state) and beta of each head. Groups: rows
kernel void delta_piece_gates(device const float * ba [[buffer(1)]], device const float * bias [[buffer(2)]], device const float * factor [[buffer(3)]], device float2 * gates [[buffer(4)]],
        uint t [[threadgroup_position_in_grid]], ushort h [[thread_index_in_simdgroup]]) {
    gates[t*VALUES + h] = float2(exp(log(1 + exp(ba[t*2*VALUES + VALUES + h] + bias[h]))*factor[h]), 1/(1 + exp(-ba[t*2*VALUES + h])));
}
// As in delta.metal: a token changes four rows of a head's state
inline void add_token(thread float4 (& s)[4], float4 key, float4 value, float decay, float beta) {
    EVERY (short j = 0; j < 4; ++j) s[j] *= decay;
    const float4 d = (value - simd_sum(float4(dot(s[0], key), dot(s[1], key), dot(s[2], key), dot(s[3], key))))*beta;
    EVERY (short j = 0; j < 4; ++j) s[j] += key*d[j];
}
// The state takes the kept rows of the check before and then the piece's, and each of these gets its output. A SIMD group has four of the 128 rows of a head's state from the first token
// to the last, so it never waits for others. Groups: 32 heads x 32 fours
kernel void delta_piece_state(constant Check & c [[buffer(0)]], device const float4 * before [[buffer(1)]], device float4 * after [[buffer(2)]], device const float4 * old_keys [[buffer(3)]], device const float4 * old_values [[buffer(4)]],
        device const float * old_gates [[buffer(5)]], device const float4 * queries [[buffer(6)]], device const float4 * keys [[buffer(7)]], device const float4 * values [[buffer(8)]], device const float2 * gates [[buffer(9)]],
        device float4 * sums [[buffer(10)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int h = at.y, four = at.x, shared = h%KEYS, place = (h*HEAD + four*4)*FOURS + lane;
    float4 s[4];
    EVERY (short j = 0; j < 4; ++j) s[j] = before[place + j*FOURS];
    for (int i = 0; i < int(c.kept); ++i) add_token(s, old_keys[(i*KEYS + shared)*FOURS + lane], old_values[(i*VALUES + h)*FOURS + four], old_gates[i*VALUES + h], old_gates[(ROWS + i)*VALUES + h]);
    for (int t = 0; t < int(c.rows); ++t) {
        const float2 g = gates[t*VALUES + h];
        add_token(s, keys[(t*KEYS + shared)*FOURS + lane], values[(t*VALUES + h)*FOURS + four], g.x, g.y);
        const float4 q = queries[(t*KEYS + shared)*FOURS + lane], r = simd_sum(float4(dot(s[0], q), dot(s[1], q), dot(s[2], q), dot(s[3], q)));
        if (lane == 0) sums[(t*VALUES + h)*FOURS + four] = r/sqrt(float(HEAD));
    }
    EVERY (short j = 0; j < 4; ++j) after[place + j*FOURS] = s[j];
}
// The same for SET tokens at once, so that nearly everything is a product of 8x8 matrices. For a row s of a head's state before the set, token t = 0 to 7 with key k, value v, decay d and beta b:
//     u[t] = b[t]*(v[t] - d[t]*(s after t - 1)*k[t])           what token t adds is u[t]*k[t]
// s after t is s*gone[t] + the sum over j <= t of u[j]*k[j]*left[j][t], where gone[t] is the product of all decays up to t, and left[j][t] of those behind j up to t. So u is a linear function of
// r[t] = v[t] - gone[t]*(s*k[t]), and the same one for all 128 rows of the state: u = r*SOLVE. It follows from the decays, the betas and the products of the keys with each other. In the same way the
// outputs are gone[t]*(s*q[t]) + u*SEEN. delta_piece_plan calculates both matrices for each head and set, [row i][column t].
// A plan: SOLVE [8][8], SEEN [8][8], gone [8], left up to the last token [8]. Two sets in front are for the kept rows of the check before, and only count if there are any. A token that
// doesn't exist has decay 1 and beta 0, so it changes nothing
constant int SOLVE = 0, SEEN = 64, GONE = 128, LEFT = 136, PLAN = 144, OLD = ROWS/SET;
// Where a lane finds its parts of SET keys or queries of a head, 32 of the 128 channels at a time.
// CUT: the chat has only `count` rows, and zeros are taken for the others of the set. What lies there nobody may multiply, not even by 0: rows that a check calculated without being asked for can be no numbers
template<bool CUT> struct Across {             // [channel][token], the right side of a product
    device const float4 * at[2];
    bool there[2];
    Across(device const float4 * all, int first, int head, ushort lane, int count = 0) { EVERY (short e = 0; e < 2; ++e) { at[e] = all + ((first + fn_of(lane) + e)*KEYS + head)*FOURS + fm_of(lane); there[e] = !CUT || first + fn_of(lane) + e < count; } }
    float4 of(short e, short i) const thread { return there[e] ? at[e][i] : 0; }
};
inline device const float4 * along(device const float4 * all, int first, int head, ushort lane) { return all + ((first + fm_of(lane))*KEYS + head)*FOURS + fn_of(lane); }          // [token][channel]
// Groups: 16 heads of keys x sets
kernel void delta_piece_plan(constant Check & c [[buffer(0)]], device const float4 * old_keys [[buffer(1)]], device const float * old_gates [[buffer(2)]], device const float4 * queries [[buffer(3)]], device const float4 * keys [[buffer(4)]],
        device const float2 * gates [[buffer(5)]], device float * plans [[buffer(6)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float kk[64], kq[64];
    const bool old = at.y < uint(OLD);
    if (old && !c.kept) return;
    const int first = (int(at.y) - (old ? 0 : OLD))*SET, count = old ? c.kept : c.rows;
    device const float4 * from = old ? old_keys : keys;
    {
        const Across<true> k(from, first, at.x, lane, count);
        const Across<false> q(queries, old ? 0 : first, at.x, lane);
        device const float4 * left = along(from, first, at.x, lane);
        const bool there = first + fm_of(lane) < count;
        simdgroup_float8x8 a = zero(), b = zero();
        EVERY (short i = 0; i < 4; ++i) {
            const float4 l0 = there ? left[8*i] : 0, l1 = there ? left[8*i + 1] : 0, k0 = k.of(0, 8*i), k1 = k.of(1, 8*i), q0 = q.of(0, 8*i), q1 = q.of(1, 8*i);
            EVERY (short s = 0; s < 4; ++s) { const simdgroup_float8x8 l = held(l0[s], l1[s]); simdgroup_multiply_accumulate(a, l, held(k0[s], k1[s]), a); simdgroup_multiply_accumulate(b, l, held(q0[s], q1[s]), b); }
        }
        const short place = fm_of(lane)*8 + fn_of(lane);
        EVERY (short e = 0; e < 2; ++e) { kk[place + e] = a.thread_elements()[e]; kq[place + e] = b.thread_elements()[e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= 2*SET) return;
    // A lane has a row of both matrices for one of the two heads that share the keys
    const int i = lane%SET, h = at.x + lane/SET*KEYS;
    device float * plan = plans + (at.y*VALUES + h)*PLAN;
    float u[SET], gone = 1, left = 1;                   // u[j]: SOLVE[i][j]*left[j][t]
    for (int t = 0; t < SET; ++t) {
        const int row = first + t;
        const float2 g = row >= count ? float2(1, 0) : old ? float2(old_gates[row*VALUES + h], old_gates[(ROWS + row)*VALUES + h]) : gates[row*VALUES + h];
        gone *= g.x;
        if (i == 0) plan[GONE + t] = gone;
        float sum = t == i;
        for (int j = i; j < t; ++j) { u[j] *= g.x; sum -= u[j]*kk[j*SET + t]; }
        u[t] = t < i ? 0 : sum*g.y;
        plan[SOLVE + i*SET + t] = u[t];
        if (t > i) left *= g.x;
        plan[SEEN + i*SET + t] = t < i ? 0 : left*kq[i*SET + t];
    }
    plan[LEFT + i] = left;
}
// s: 8 rows of a head's state, a lane's float4 of them for each 32 channels: channel 4*j + n of matrix n is its column j. Without OUT these are the kept rows of the check before, and there are `count` of them
template<bool OUT> inline void add_set(thread float4 (& s)[4][2], device const float4 * keys, device const float4 * queries, device const float * values, device const float * plan, device float * sums, int first, int h, int row, ushort lane, int count = 0) {
    const short fn = fn_of(lane), fm = fm_of(lane);
    const int shared = h%KEYS, head = (first*VALUES + h)*HEAD + row, next = VALUES*HEAD;
    const Across<!OUT> k(keys, first, shared, lane, count);
    const Across<false> q(queries, OUT ? first : 0, shared, lane);
    simdgroup_float8x8 sk = zero(), sq = zero();
    EVERY (short i = 0; i < 4; ++i) {
        const float4 k0 = k.of(0, 8*i), k1 = k.of(1, 8*i), q0 = OUT ? q.of(0, 8*i) : 0, q1 = OUT ? q.of(1, 8*i) : 0;
        EVERY (short n = 0; n < 4; ++n) {
            const simdgroup_float8x8 m = held(s[i][0][n], s[i][1][n]);
            simdgroup_multiply_accumulate(sk, m, held(k0[n], k1[n]), sk);
            if (OUT) simdgroup_multiply_accumulate(sq, m, held(q0[n], q1[n]), sq);
        }
    }
    const float2 gone(plan[GONE + fn], plan[GONE + fn + 1]), left(plan[LEFT + fn], plan[LEFT + fn + 1]);
    const float2 r = float2(k.there[0] ? values[head + fn*next] : 0, k.there[1] ? values[head + (fn + 1)*next] : 0) - gone*float2(sk.thread_elements()[0], sk.thread_elements()[1]);
    const simdgroup_float8x8 u = held(r.x, r.y)*held(plan[SOLVE + fm*SET + fn], plan[SOLVE + fm*SET + fn + 1]);
    const float2 added(u.thread_elements()[0], u.thread_elements()[1]);
    if (OUT) {
        const simdgroup_float8x8 seen = u*held(plan[SEEN + fm*SET + fn], plan[SEEN + fm*SET + fn + 1]);
        EVERY (short e = 0; e < 2; ++e) sums[head + (fn + e)*next] = (gone[e]*sq.thread_elements()[e] + seen.thread_elements()[e])/sqrt(float(HEAD));
    }
    const simdgroup_float8x8 add = held(added.x*left.x, added.y*left.y);
    const float all = plan[GONE + SET - 1];
    device const float4 * kept = along(keys, first, shared, lane);
    const bool there = OUT || first + fm < count;
    EVERY (short i = 0; i < 4; ++i) {
        const float4 k0 = there ? kept[8*i] : 0, k1 = there ? kept[8*i + 1] : 0;
        EVERY (short n = 0; n < 4; ++n) {
            simdgroup_float8x8 m = held(s[i][0][n]*all, s[i][1][n]*all);
            simdgroup_multiply_accumulate(m, add, held(k0[n], k1[n]), m);
            s[i][0][n] = m.thread_elements()[0]; s[i][1][n] = m.thread_elements()[1];
        }
    }
}
// Groups: 16 times 8 rows of a head's state x 32 heads. Writes up to 7 rows of sums behind the last one
kernel void delta_piece_blocks(constant Check & c [[buffer(0)]], device const float4 * before [[buffer(1)]], device float4 * after [[buffer(2)]], device const float4 * old_keys [[buffer(3)]], device const float * old_values [[buffer(4)]],
        device const float4 * queries [[buffer(5)]], device const float4 * keys [[buffer(6)]], device const float * values [[buffer(7)]], device const float * plans [[buffer(8)]], device float * sums [[buffer(9)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int h = at.y, row = at.x*8 + fm_of(lane), place = (h*HEAD + row)*FOURS + fn_of(lane);
    float4 s[4][2];
    EVERY (short i = 0; i < 4; ++i) EVERY (short e = 0; e < 2; ++e) s[i][e] = before[place + 8*i + e];
    if (c.kept) for (int b = 0; b < OLD; ++b) add_set<false>(s, old_keys, queries, old_values, plans + (b*VALUES + h)*PLAN, sums, b*SET, h, row, lane, c.kept);
    for (int b = 0; b < (int(c.rows) + SET - 1)/SET; ++b) add_set<true>(s, keys, queries, values, plans + ((OLD + b)*VALUES + h)*PLAN, sums, b*SET, h, row, lane);
    EVERY (short i = 0; i < 4; ++i) EVERY (short e = 0; e < 2; ++e) after[place + 8*i + e] = s[i][e];
}
// Norm of a head, and its gate. Groups: 32 heads x sets of SET rows
kernel void delta_piece_gate(constant Check & c [[buffer(0)]], device const float4 * sums [[buffer(1)]], device const float4 * gamma [[buffer(2)]], device const float4 * products [[buffer(3)]], device half4 * out [[buffer(4)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int h = at.x, first = at.y*SET, end = min(first + SET, int(c.rows));
    for (int t = first; t < end; ++t) {
        const float4 v = sums[(t*VALUES + h)*FOURS + lane], z = products[t*PRODUCTS/4 + CHANNELS/4 + h*FOURS + lane];
        out[(t*VALUES + h)*FOURS + lane] = half4(v*(1/sqrt(simd_sum(dot(v, v))/HEAD + EPS))*gamma[lane]/(1 + exp(-z)));
    }
}
