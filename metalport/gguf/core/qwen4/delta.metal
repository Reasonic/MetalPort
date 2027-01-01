// Qwen4's delta net in 3 steps, weights in the file's order, FP32. What it calculates is in qwen4_plain.metal, what a chat keeps of it in qwen4.h.
//   input    2,048 values to q, k, v before their convolution and the gate z (12,288), Q5_K
//   middle   everything between the two products, for one chat whose rows are a chain
//   output   4,096 values to 2,048, Q8_0
// Products: 8x8 matrices for sets of 8 rows, also for a single one. On an M4 Max that was as fast as dot products at 1 row, and faster from 2 rows on: a layer takes 102 us at 1 row, 114 at 4,
// 119 at 8. SIMD groups of a thread group take the inputs in turns, as GROUPS says. On an M5 the matrix unit does the products, see delta_unit.metal.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
constant int WIDTH = 2048, HEAD = 128, KEYS = 16, VALUES = 32, CHANNELS = 8192, PRODUCTS = CHANNELS + VALUES*HEAD, WINDOW = 3, ROWS = 16;
constant float EPS = 1e-6f;
#include "qwen4/tiles.metalh"
#include "qwen4/q5.metalh"
constant int INPUT_LINE = WIDTH/256*Q5::BYTES, OUTPUT_LINE = VALUES*HEAD/32*34;

// The sums of all SIMD groups, [tiles][lane's two rows]
template<short TILES, short GROUPS> inline void tiles_end(threadgroup float2 (& parts)[GROUPS][TILES][32], device float * out, int line, int first, ushort lane, ushort sg) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= TILES) return;
    float2 v = 0;
    EVERY (short i = 0; i < GROUPS; ++i) v += parts[i][sg][lane];
    EVERY (short e = 0; e < 2; ++e) { const int row = first + fn_of(lane) + e; if (row < rows) out[row*line + sg*8 + fm_of(lane)] = v[e]; }
}
// All codes of a block are loaded before the first product (with dots that won 15% on an M4 Max). Groups: PRODUCTS/8/TILES x sets of 8 rows
template<short TILES, short GROUPS> kernel void delta_input_tiles(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[GROUPS][TILES][32];
    const int first = at.y*8, output = at.x*TILES*8;
    const short place = 4*fn_of(lane);
    const Inputs in(x, first, WIDTH, lane);
    simdgroup_float8x8 sum[TILES];
    EVERY (short t = 0; t < TILES; ++t) sum[t] = zero();
    for (short b = sg; b < WIDTH/256; b += GROUPS) {
        Q5 q[TILES]; uint2 high[TILES], low[4][TILES];
        EVERY (short t = 0; t < TILES; ++t) { device const uchar * z = w + (output + t*8 + fm_of(lane))*INPUT_LINE + b*Q5::BYTES; q[t] = Q5(z); high[t] = *(device const packed_uint2 *) (z + Q5::HIGH + place); }
        EVERY (short p = 0; p < 4; ++p) EVERY (short t = 0; t < TILES; ++t) low[p][t] = *(device const packed_uint2 *) (w + (output + t*8 + fm_of(lane))*INPUT_LINE + b*Q5::BYTES + Q5::LOW + 32*p + place);
        EVERY (short k = 0; k < 8; ++k) {
            const float4 x0 = in.x[0][64*b + 8*k], x1 = in.x[1][64*b + 8*k];
            EVERY (short t = 0; t < TILES; ++t) {
                const float2 p = q[t].pair(k);
                const uint2 c = Q5::codes(low[k/2][t], high[t], k);
                const float4 m0 = fma(float4(as_type<uchar4>(c.x)), p.x, -p.y), m1 = fma(float4(as_type<uchar4>(c.y)), p.x, -p.y);
                EVERY (short s = 0; s < 4; ++s) simdgroup_multiply_accumulate(sum[t], held(m0[s], m1[s]), held(x0[s], x1[s]), sum[t]);
            }
        }
    }
    EVERY (short t = 0; t < TILES; ++t) parts[sg][t][lane] = float2(sum[t].thread_elements()[0], sum[t].thread_elements()[1]);
    tiles_end<TILES, GROUPS>(parts, out + output, PRODUCTS, first, lane, sg);
}
// Groups: WIDTH/8/TILES x sets of 8 rows
template<short TILES, short GROUPS> kernel void delta_output_tiles(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[GROUPS][TILES][32];
    const int first = at.y*8, output = at.x*TILES*8;
    const Inputs in(x, first, VALUES*HEAD, lane);
    EVERY (short t = 0; t < TILES; ++t) {
        simdgroup_float8x8 sum = q8_tile(w + (output + t*8 + fm_of(lane))*OUTPUT_LINE, in, sg, GROUPS, VALUES*HEAD/32, lane);
        parts[sg][t][lane] = float2(sum.thread_elements()[0], sum.thread_elements()[1]);
    }
    tiles_end<TILES, GROUPS>(parts, out + output, WIDTH, first, lane, sg);
}

// One token changes four rows of a head's state: decay, and beta*(value - S*key) times the key. A lane has 4 of the 128 columns
inline void add_token(thread float4 (& s)[4], float4 key, float4 value, float decay, float beta) {
    EVERY (short j = 0; j < 4; ++j) s[j] *= decay;
    const float4 d = (value - simd_sum(float4(dot(s[0], key), dot(s[1], key), dot(s[2], key), dot(s[3], key))))*beta;
    EVERY (short j = 0; j < 4; ++j) s[j] += key*d[j];
}
// Everything between the two products for one chat (experts' idea: one thread group for each of the 32 heads of v, so nothing waits for other heads). Head h uses q and k of head h%16,
// and the first 16 store them. MOST: rows there is room for
struct Middle { uint half_too; };                   // the matrix unit wants the output in FP16
template<short MOST> kernel void delta_middle(constant Check & c [[buffer(0)]], device const float4 * products [[buffer(1)]], device const float * ba [[buffer(2)]], device const float4 * filter [[buffer(3)]], device const float * bias [[buffer(4)]],
        device const float * factor [[buffer(5)]], device const float4 * gamma [[buffer(6)]], device const float4 * old_window [[buffer(7)]], device float4 * window [[buffer(8)]], device const float4 * before [[buffer(9)]],
        device float4 * after [[buffer(10)]], device const float4 * old_keys [[buffer(11)]], device float4 * keys [[buffer(12)]], device const float4 * old_values [[buffer(13)]], device float4 * values [[buffer(14)]],
        device const float * old_gates [[buffer(15)]], device float * gates [[buffer(16)]], device float4 * out [[buffer(17)]], device half4 * out16 [[buffer(18)]], constant Middle & p [[buffer(30)]],
        uint h [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float4 queries[MOST][32], own[MOST][32], sums[MOST][32];
    threadgroup float decay[MOST], beta[MOST];
    const int shared = h%KEYS;
    const bool mine = h < uint(KEYS);
    // 1. A SIMD group has one row of q, k or v: convolution along the chain, SiLU, and length 1 for q and k
    for (int u = sg; u < 3*rows; u += sgs) {
        const int t = u/3, kind = u%3, column = (kind == 0 ? shared : kind == 1 ? KEYS + shared : 2*KEYS + h)*HEAD/4 + lane;
        float4 v[WINDOW + 1], r;
        EVERY (short i = 0; i <= WINDOW; ++i) v[i] = t + i < WINDOW ? old_window[(c.kept + t + i)*CHANNELS/4 + column] : products[(t + i - WINDOW)*PRODUCTS/4 + column];
        EVERY (short n = 0; n < 4; ++n) r[n] = dot(float4(v[0][n], v[1][n], v[2][n], v[3][n]), filter[column*4 + n]);
        r = r/(1 + exp(-r));
        if (kind == 2 || mine) {
            window[(WINDOW + t)*CHANNELS/4 + column] = v[WINDOW];
            for (int j = t; j < WINDOW; j += rows) {        // what the next check finds as its older rows. After a prompt these are the last ones of it
                const int from = c.open ? j : rows + j;
                window[j*CHANNELS/4 + column] = from < WINDOW ? old_window[(c.kept + from)*CHANNELS/4 + column] : products[(from - WINDOW)*PRODUCTS/4 + column];
            }
        }
        if (kind < 2) r *= 1/sqrt(simd_sum(dot(r, r)) + EPS);
        if (kind == 0) queries[t][lane] = r;
        else if (kind == 2) values[(t*VALUES + h)*HEAD/4 + lane] = r;
        else { own[t][lane] = r; if (mine) keys[(t*KEYS + shared)*HEAD/4 + lane] = r; }
    }
    if (sg == 0 && lane < rows) {
        const float a = exp(log(1 + exp(ba[lane*2*VALUES + VALUES + h] + bias[h]))*factor[h]), b = 1/(1 + exp(-ba[lane*2*VALUES + h]));
        decay[lane] = a; beta[lane] = b;
        gates[lane*VALUES + h] = a; gates[(ROWS + lane)*VALUES + h] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    // 2. A SIMD group has four of the state's 128 rows at a time: the accepted rows of the check before, then this check's
    for (int four = sg; four < HEAD/4; four += sgs) {
        const int place = (h*HEAD + four*4)*HEAD/4 + lane;
        float4 s[4];
        EVERY (short j = 0; j < 4; ++j) s[j] = before[place + j*HEAD/4];
        for (int i = 0; i < int(c.kept); ++i) add_token(s, old_keys[(i*KEYS + shared)*HEAD/4 + lane], old_values[(i*VALUES + h)*HEAD/4 + four], old_gates[i*VALUES + h], old_gates[(ROWS + i)*VALUES + h]);
        if (c.open) EVERY (short j = 0; j < 4; ++j) after[place + j*HEAD/4] = s[j];
        for (int t = 0; t < rows; ++t) {
            add_token(s, own[t][lane], values[(t*VALUES + h)*HEAD/4 + four], decay[t], beta[t]);
            const float4 q = queries[t][lane], r = simd_sum(float4(dot(s[0], q), dot(s[1], q), dot(s[2], q), dot(s[3], q)));
            if (lane == 0) sums[t][four] = r/sqrt(float(HEAD));
        }
        if (!c.open) EVERY (short j = 0; j < 4; ++j) after[place + j*HEAD/4] = s[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 3. Norm of the head, and its gate. A SIMD group has one row
    for (int t = sg; t < rows; t += sgs) {
        const float4 v = sums[t][lane], z = products[t*PRODUCTS/4 + (CHANNELS + h*HEAD)/4 + lane];
        const float4 r = v*(1/sqrt(simd_sum(dot(v, v))/HEAD + EPS))*gamma[lane]/(1 + exp(-z));
        const int to = (t*VALUES + h)*HEAD/4 + lane;
        if (p.half_too) out16[to] = half4(r); else out[to] = r;
    }
}
#define NAMED(NAME, KERNEL, ...) template [[host_name(NAME)]] kernel decltype(KERNEL<__VA_ARGS__>) KERNEL<__VA_ARGS__>;
NAMED("delta_middle_4", delta_middle, 4) NAMED("delta_middle_8", delta_middle, 8) NAMED("delta_middle_16", delta_middle, 16)
NAMED("delta_input_tiles", delta_input_tiles, 2, 8) NAMED("delta_output_tiles", delta_output_tiles, 1, 16)
