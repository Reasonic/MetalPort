// Muse's attention, and the join between two parts, for chips with SIMD matrices. Fast mode only: sums in another order, queries in FP16. The steps are in attention.mm.
// Weights lie in the order q4.tiles16, text comes in FP16 together with the sum of each 256 values.
#include "q4_tiles16.metalh"
#include "muse_attention.metalh"
#ifndef READ
#define READ 0          // 1: only reading the weights, for the test's times
#endif
inline short2 mu_place(ushort l) { return short2(((l/4) & 4) + (l/2)%4, ((l/4) & 2)*2 + (l%2)*2); }      // row and first column of an 8 x 8 matrix that a thread holds
constant bool one_row = rows == 1; constant short sets = rows > 8 ? 2 : 1;           // eight rows of text are the columns of one 8 x 8 matrix
// What a SIMD group adds up for 16 outputs. Many rows: [rows/8][outputs/8][two rows of text]. One row: [0][outputs/8][0], still to be added over the lanes with the same output.
struct mu_sums { float v[2][2][2]; };
inline void mu_add(Tiles16 w, uint m, uint b, device const half4 * x, device const float * own, int in, ushort lane, short2 place, thread mu_sums & acc) {      // x and own: of row 0, own has the sums
    device const uint4 * code = w.tile(m, b) + lane; uint4 z[4]; MU_UNROLL (short c = 0; c < 4; ++c) z[c] = code[c*32];
    const float2 pair[2] = {float2(w.pair(m*16 + place.x, b)), float2(w.pair(m*16 + 8 + place.x, b))};
#if READ
    const uint4 all = z[0] ^ z[1] ^ z[2] ^ z[3]; if (all.x == 0x12345678u && all.y == all.z && all.w == 7 && pair[0].x + pair[1].y == 3) acc.v[0][0][0] = 1; return;
#endif
    x += b*64; const int blocks = in/256;
    if (one_row) {
        float2 s[2] = {0, 0}; x += place.y;
        MU_UNROLL (short p = 0; p < 8; ++p) { const half4 v0 = x[8*p], v1 = x[8*p + 1]; MU_UNROLL (short t = 0; t < 2; ++t) MU_UNROLL (short k = 0; k < 4; ++k) s[t] = fma(float2(as_type<half2>(((z[p/2][t*2 + p%2] >> (4*k)) & 0x000f000fu) << 6 | 0x48004800u)), float2(v0[k], v1[k]), s[t]); }
        MU_UNROLL (short t = 0; t < 2; ++t) acc.v[0][t][0] += 2*pair[t].x*(s[t].x + s[t].y) - (16*pair[t].x + pair[t].y)*own[b]/4;
        return;
    }
    device const half4 * text[2][2]; float2 sum[2]; simdgroup_float8x8 r[2][2];
    MU_UNROLL (short g = 0; g < 2; ++g) if (g < sets) { MU_UNROLL (short e = 0; e < 2; ++e) { const int row = min(8*g + place.y + e, rows - 1); text[g][e] = x + row*(in/4) + place.x; sum[g][e] = own[row*blocks + b]; } MU_UNROLL (short t = 0; t < 2; ++t) r[g][t] = make_filled_simdgroup_matrix<float, 8>(0.0f); }
    MU_UNROLL (short p = 0; p < 8; ++p) {
        simdgroup_half8x8 y[2][4]; MU_UNROLL (short g = 0; g < 2; ++g) if (g < sets) MU_UNROLL (short e = 0; e < 2; ++e) { const half4 v = text[g][e][8*p]; MU_UNROLL (short k = 0; k < 4; ++k) y[g][k].thread_elements()[e] = v[k]; }
        MU_UNROLL (short t = 0; t < 2; ++t) MU_UNROLL (short k = 0; k < 4; ++k) {
            simdgroup_half8x8 a; const half2 c = as_type<half2>(((z[p/2][t*2 + p%2] >> (4*k)) & 0x000f000fu) << 6 | 0x48004800u); a.thread_elements()[0] = c.x; a.thread_elements()[1] = c.y;      // 8 + code/2
            MU_UNROLL (short g = 0; g < 2; ++g) if (g < sets) simdgroup_multiply_accumulate(r[g][t], a, y[g][k], r[g][t]);
        }
    }
    MU_UNROLL (short g = 0; g < 2; ++g) if (g < sets) MU_UNROLL (short t = 0; t < 2; ++t) MU_UNROLL (short e = 0; e < 2; ++e) acc.v[g][t][e] = fma(2*pair[t].x, r[g][t].thread_elements()[e], fma(-16*pair[t].x - pair[t].y, sum[g][e], acc.v[g][t][e]));
}
// What a SIMD group has, to part[row][output].
template<short OUT> inline void mu_put(thread const mu_sums & acc, threadgroup float (* part)[OUT], short at, short2 place) {
    if (one_row) { MU_UNROLL (short t = 0; t < 2; ++t) { float v = acc.v[0][t][0]; v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 8); if (place.y == 0) part[0][at + t*8 + place.x] = v; } return; }
    MU_UNROLL (short g = 0; g < 2; ++g) if (g < sets) MU_UNROLL (short t = 0; t < 2; ++t) MU_UNROLL (short e = 0; e < 2; ++e) part[g*8 + place.y + e][at + t*8 + place.x] = acc.v[g][t][e];
}
// outputs: how many the matrix has. to: values of a row of `out`, or with VALUES where the layer's share of a block begins, in values.
struct mu_product_args { int outputs, to; };
// 16 outputs a thread group of 8 SIMD groups, which take turns with the blocks of 256 inputs. VALUES: the output goes to the store of the chat in Check, else to rows of `out`.
template<int IN, bool VALUES> kernel void mu_product(constant Check & a [[buffer(0)]], device const uchar * weights [[buffer(1)]], device const half4 * x [[buffer(2)]], device const float * factor [[buffer(3)]], device const float * own [[buffer(4)]], device float * out [[buffer(5)]],
        constant mu_product_args & o [[buffer(30)]], uint m [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort id [[thread_index_in_threadgroup]]) {
    threadgroup float part[8][16][16]; const short2 at = mu_place(lane); const Tiles16 w(weights, IN, o.outputs); if (VALUES) { x += a.row*(IN/4); own += a.row*(IN/256); factor += a.row; }
    mu_sums acc; MU_UNROLL (short i = 0; i < 8; ++i) acc.v[i/4][i/2%2][i%2] = 0;
    for (short b = sg; b < IN/256; b += 8) mu_add(w, m, b, x, own, IN, lane, at, acc);
#if READ
    if (acc.v[0][0][0] == 1) out[0] = 1;
#else
    mu_put<16>(acc, part[sg], 0, at); threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id < 16*rows) { const short r = id/16, c = id%16; float v = 0; MU_UNROLL (short s = 0; s < 8; ++s) v += part[s][r][c]; v *= factor[r]; const int place = m*16 + c;
        if (VALUES) { const int token = a.stored + r; ((device const mu_block *) out)[token/MU_BLOCK].at[o.to + ((2 + place/128)*MU_BLOCK + token%MU_BLOCK)*128 + place%128] = half(v); }
        else out[r*o.to + place] = v; }
#endif
}
template [[host_name("mu_query")]] kernel decltype(mu_product<6656, false>) mu_product<6656, false>;
template [[host_name("mu_value")]] kernel decltype(mu_product<6656, true>) mu_product<6656, true>;
template [[host_name("mu_output")]] kernel decltype(mu_product<4096, false>) mu_product<4096, false>;
template [[host_name("mu_fuse")]] kernel decltype(mu_product<33280, false>) mu_product<33280, false>;      // for the draft: five inputs behind each other
// Keys: a thread group has a whole head of 128, so it also norms, turns and stores them. Eight SIMD groups share the outputs, and with 16 or 24 two or three share the inputs.
// There are only two such thread groups, and with 8 SIMD groups each of them would be the last to finish: 26 blocks of weights one after the other.
kernel void mu_key(constant Check & a [[buffer(0)]], device const uchar * weights [[buffer(1)]], device const half4 * x [[buffer(2)]], device const float * own [[buffer(3)]], device const float * norm [[buffer(4)]], device const Line * lines [[buffer(5)]], device const mu_block * table [[buffer(6)]],
        constant mu_attend_args & o [[buffer(30)]], uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort all [[simdgroups_per_threadgroup]]) {
    threadgroup float raw[3][16][128]; const short share = all/8; const short2 at = mu_place(lane); const Tiles16 w(weights, 6656, 256); x += a.row*1664; own += a.row*26;
    mu_sums acc; MU_UNROLL (short i = 0; i < 8; ++i) acc.v[i/4][i/2%2][i%2] = 0;
    for (short b = sg/8; b < 26; b += share) mu_add(w, g*8 + sg%8, b, x, own, 6656, lane, at, acc);
#if READ
    if (acc.v[0][0][0] == 1) table[0].at[0] = 1;
#else
    mu_put<128>(acc, raw[sg/8], sg%8*16, at); threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short r = sg; r < rows; r += all) {          // the norm takes the text's factor out again
        const int token = a.stored + r; device half2 * to = (device half2 *) (table[token/MU_BLOCK].at + o.at + (g*MU_BLOCK + token%MU_BLOCK)*128);
        float2 u = 0, v = 0; for (short i = 0; i < share; ++i) { threadgroup const float2 * k = (threadgroup const float2 *) raw[i][r]; u += k[lane]; v += k[32 + lane]; } const float f = 1/sqrt(simd_sum(dot(u, u) + dot(v, v))/128 + MU_EPS);
        MU_UNROLL (short j = 0; j < 2; ++j) { const short i = j*32 + lane; const float2 y = (j ? v : u)*f*((device const float2 *) norm)[i], t = o.window ? mu_turn(a.first + lines[r].depth, i) : float2(1, 0); to[i] = half2(y.x*t.x - y.y*t.y, y.x*t.y + y.y*t.x); }
    }
#endif
}
// A SIMD group has 8 questions: 8 heads of one row, and takes the stored tokens in chunks of 32. Every thread loads its own elements of the matrices, as half4, so matrix i has every fourth value of a head.
// No maximum for the softmax: keys and questions are normed (1 and 3.87), so no score is above 43.8 and exp stays far inside FP32.
// Groups: parts of the text, heads of keys, groups of questions. A row sees all stored tokens and those rows of its check whose bit is in `sees`.
// PROMPT: a piece of a prompt instead of a check. Up to 1,024 rows in a chain, products in FP16, and `rows` is Check's, so that one pipeline does all numbers of rows.
// COPY: the SIMD groups of a thread group share a copy of each chunk. That only pays with many rows, when reading the same keys again and again would take longer than multiplying.
inline short mu_value(short i, short j) { return i/4*32 + j*4 + i%4; }
// One chunk: 32 tokens from `first` on, for the 8 questions in `in`. P: where keys and values are, 32 x half4 a token.
template<typename P> inline void mu_chunk(P k, P v, int first, thread const mu_seen & seen, short2 place, thread const simdgroup_half8x8 (& in)[16], thread simdgroup_float8x8 (& res)[16], thread float & sum) {
    simdgroup_float8x8 x[4];
    MU_UNROLL (short b = 0; b < 4; ++b) {
        x[b] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        MU_UNROLL (short g = 0; g < 4; ++g) { const P z = k + (b*8 + place.y)*32 + g*8 + place.x; const half4 one = z[0], two = z[32];
            MU_UNROLL (short j = 0; j < 4; ++j) { simdgroup_half8x8 key; key.thread_elements()[0] = one[j]; key.thread_elements()[1] = two[j]; simdgroup_multiply_accumulate(x[b], in[g*4 + j], key, x[b]); } }
        MU_UNROLL (short e = 0; e < 2; ++e) { const float y = seen(first + 8*b + place.y + e) ? exp(x[b].thread_elements()[e]*0.08838834764831845f) : 0; x[b].thread_elements()[e] = y; sum += y; }
    }
    MU_UNROLL (short b = 0; b < 4; ++b) MU_UNROLL (short g = 0; g < 4; ++g) { const P z = v + (b*8 + place.x)*32 + g*8 + place.y; const half4 one = z[0], two = z[1];
        MU_UNROLL (short j = 0; j < 4; ++j) { simdgroup_half8x8 value; value.thread_elements()[0] = one[j]; value.thread_elements()[1] = two[j]; simdgroup_multiply_accumulate(res[g*4 + j], x[b], value, res[g*4 + j]); } }
}
template<bool PROMPT, bool COPY, typename Q> kernel void mu_attend(constant Check & t [[buffer(0)]], device const Q * q [[buffer(1)]], device const float * norm [[buffer(2)]], device const Line * lines [[buffer(3)]], device const mu_block * table [[buffer(4)]],
        device half * out [[buffer(5)]], device float * ends [[buffer(6)]], constant mu_attend_args & a [[buffer(30)]],
        ushort3 at [[threadgroup_position_in_grid]], ushort3 of [[threadgroups_per_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]], ushort id [[thread_index_in_threadgroup]]) {
    threadgroup half4 copy[COPY ? 2048 : 1];
    const int mine = at.z*sgs + sg, all = PROMPT ? int(t.rows) : rows, row = min(mine/2, all - 1), stored = t.stored; const bool real = mine/2 < all; if (!COPY && !real) return;
    const short2 place = mu_place(lane); const int head = at.y*16 + mine%2*8 + place.x, position = t.first + (PROMPT ? row : int(lines[row].depth)); q += (row*32 + head)*128;
    float s = 0; MU_UNROLL (short i = 0; i < 8; ++i) { const float4 x = float4(((device const vec<Q, 4> *) q)[place.y/2*8 + i]); s += dot(x, x); } s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 8);
    const float f = 1/sqrt(s/128 + MU_EPS);
    simdgroup_half8x8 in[16]; simdgroup_float8x8 res[16];
    MU_UNROLL (short i = 0; i < 16; ++i) {
        MU_UNROLL (short e = 0; e < 2; ++e) {
            const short v = mu_value(i, place.y + e), c = v & ~1; const float2 x = float2(q[c], q[c + 1])*float2(norm[c], norm[c + 1])*f, r = a.window ? mu_turn(position, c/2) : float2(1, 0);
            in[i].thread_elements()[e] = half(v & 1 ? x.x*r.y + x.y*r.x : x.x*r.x - x.y*r.y);
        }
        res[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const mu_seen seen = {a.window ? max(0, position + 1 - a.window) : 0, stored, row, all, PROMPT ? 0 : lines[row].sees, PROMPT}; float sum = 0;
    const int begin = COPY ? (a.window ? max(0, int(t.first) + int(at.z*sgs/2) + 1 - a.window) : 0) : seen.from;       // with a copy all of a group walk together
    for (int c = begin/32 + at.x; c*32 < stored + all; c += of.x) {
        device const half4 * k = (device const half4 *) (table[c/(MU_BLOCK/32)].at + a.at + (at.y*MU_BLOCK + c%(MU_BLOCK/32)*32)*128), * v = k + 2*MU_BLOCK*32;
        const bool none = !real || c*32 + 31 < seen.from || (PROMPT && c*32 > stored + row);
        if (COPY) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short i = id; i < 1024; i += sgs*32) { copy[i] = k[i]; copy[1024 + i] = v[i]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!none) mu_chunk((threadgroup const half4 *) copy, (threadgroup const half4 *) copy + 1024, c*32, seen, place, in, res, sum);
        } else if (!none) mu_chunk(k, v, c*32, seen, place, in, res, sum);
    }
    if (!real) return;
    sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 8);
    const int o = (row*32 + head)*of.x + at.x; const float w = sum > 0 ? 1/sum : 0;            // [row][head][part]
    MU_UNROLL (short i = 0; i < 16; ++i) MU_UNROLL (short e = 0; e < 2; ++e) out[o*128 + mu_value(i, place.y + e)] = half(res[i].thread_elements()[e]*w);
    if (place.y == 0) ends[o] = sum;
}
template [[host_name("mu_attend")]] kernel decltype(mu_attend<false, false, float>) mu_attend<false, false, float>;
template [[host_name("mu_prompt_attend")]] kernel decltype(mu_attend<true, false, half>) mu_attend<true, false, half>;
template [[host_name("mu_prompt_attend_copy")]] kernel decltype(mu_attend<true, true, half>) mu_attend<true, true, half>;
// A product for a piece of a prompt: 16 outputs of 8*SETS rows a thread group, so that a weight is read once for all of them. There is always room for rows up to the next multiple of 32.
// Groups: outputs/16 x pieces of 8*SETS rows, 8 SIMD groups each
template<int IN, short SETS, typename OUT> kernel void mu_prompt_product(device const uchar * weights [[buffer(1)]], device const half4 * x [[buffer(2)]], device const float * factor [[buffer(3)]], device const float * own [[buffer(4)]], device OUT * out [[buffer(5)]],
        constant mu_product_args & o [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort id [[thread_index_in_threadgroup]]) {
    threadgroup float part[8][SETS*8][16]; const int first = at.y*8*SETS, blocks = IN/256; const short2 place = mu_place(lane); const Tiles16 w(weights, IN, o.outputs); x += first*(IN/4); own += first*blocks; factor += first; out += first*o.to + at.x*16;
    float acc[SETS][2][2]; MU_UNROLL (short g = 0; g < SETS; ++g) MU_UNROLL (short i = 0; i < 4; ++i) acc[g][i/2][i%2] = 0;
    for (short b = sg; b < blocks; b += 8) {
        device const uint4 * code = w.tile(at.x, b) + lane; uint4 z[4]; MU_UNROLL (short c = 0; c < 4; ++c) z[c] = code[c*32];
        simdgroup_float8x8 r[SETS][2]; MU_UNROLL (short g = 0; g < SETS; ++g) MU_UNROLL (short t = 0; t < 2; ++t) r[g][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        MU_UNROLL (short p = 0; p < 8; ++p) {
            simdgroup_half8x8 y[SETS][4]; MU_UNROLL (short g = 0; g < SETS; ++g) MU_UNROLL (short e = 0; e < 2; ++e) { const half4 v = x[(8*g + place.y + e)*(IN/4) + b*64 + 8*p + place.x]; MU_UNROLL (short k = 0; k < 4; ++k) y[g][k].thread_elements()[e] = v[k]; }
            MU_UNROLL (short t = 0; t < 2; ++t) MU_UNROLL (short k = 0; k < 4; ++k) {
                simdgroup_half8x8 a; const half2 c = as_type<half2>(((z[p/2][t*2 + p%2] >> (4*k)) & 0x000f000fu) << 6 | 0x48004800u); a.thread_elements()[0] = c.x; a.thread_elements()[1] = c.y;      // 8 + code/2
                MU_UNROLL (short g = 0; g < SETS; ++g) simdgroup_multiply_accumulate(r[g][t], a, y[g][k], r[g][t]);
            }
        }
        MU_UNROLL (short t = 0; t < 2; ++t) { const float2 pair = float2(w.pair(at.x*16 + t*8 + place.x, b)); MU_UNROLL (short g = 0; g < SETS; ++g) MU_UNROLL (short e = 0; e < 2; ++e)
            acc[g][t][e] = fma(2*pair.x, r[g][t].thread_elements()[e], fma(-16*pair.x - pair.y, own[(8*g + place.y + e)*blocks + b], acc[g][t][e])); }
    }
    MU_UNROLL (short g = 0; g < SETS; ++g) MU_UNROLL (short t = 0; t < 2; ++t) MU_UNROLL (short e = 0; e < 2; ++e) part[sg][g*8 + place.y + e][t*8 + place.x] = acc[g][t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short i = id; i < SETS*128; i += 256) { float v = 0; MU_UNROLL (short s = 0; s < 8; ++s) v += part[s][i/16][i%16]; out[i/16*o.to + i%16] = OUT(v*factor[i/16]); }
}
#define MU_PROMPT(NAME, IN, SETS, OUT) template [[host_name(NAME #SETS)]] kernel decltype(mu_prompt_product<IN, SETS, OUT>) mu_prompt_product<IN, SETS, OUT>;
MU_PROMPT("mu_prompt_query_", 6656, 1, half) MU_PROMPT("mu_prompt_query_", 6656, 2, half) MU_PROMPT("mu_prompt_query_", 6656, 3, half) MU_PROMPT("mu_prompt_query_", 6656, 4, half)
MU_PROMPT("mu_prompt_output_", 4096, 1, float) MU_PROMPT("mu_prompt_output_", 4096, 2, float) MU_PROMPT("mu_prompt_output_", 4096, 3, float) MU_PROMPT("mu_prompt_output_", 4096, 4, float)
// Keys and values of a piece of a prompt, as the products give them: keys are normed and turned, both are stored. Groups: rows x heads
kernel void mu_prompt_store(constant Check & a [[buffer(0)]], device const half2 * keys [[buffer(1)]], device const half4 * values [[buffer(2)]], device const float2 * norm [[buffer(3)]], device const mu_block * table [[buffer(4)]], constant mu_attend_args & o [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int token = a.stored + at.x, from = at.x*2 + at.y; device half * to = table[token/MU_BLOCK].at + o.at + (at.y*MU_BLOCK + token%MU_BLOCK)*128; keys += from*64;
    const float2 u = float2(keys[lane]), v = float2(keys[32 + lane]); const float f = 1/sqrt(simd_sum(dot(u, u) + dot(v, v))/128 + MU_EPS);
    MU_UNROLL (short j = 0; j < 2; ++j) { const short i = j*32 + lane; const float2 y = (j ? v : u)*f*norm[i], t = o.window ? mu_turn(a.first + at.x, i) : float2(1, 0); ((device half2 *) to)[i] = half2(y.x*t.x - y.y*t.y, y.x*t.y + y.y*t.x); }
    ((device half4 *) (to + 2*MU_BLOCK*128))[lane] = values[from*32 + lane];
}
// As mu_gate, for a piece of a prompt: the gate in FP16. SUMS: also the sum of each 256 values, and a factor of 1. Groups: rows x heads, or pairs of heads with two SIMD groups each
template<bool SUMS> kernel void mu_prompt_gate(device const half4 * in [[buffer(1)]], device const float * ends [[buffer(2)]], device const half4 * gate [[buffer(3)]], device half4 * out [[buffer(4)]], device float * factor [[buffer(5)]], device float * sums [[buffer(6)]], constant int & parts [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[2]; const int h = at.x*32 + (SUMS ? at.y*2 + sg : at.y); float total = 0; float4 res = 0;
    for (int p = h*parts; p < (h + 1)*parts; ++p) { total += ends[p]; res += ends[p]*float4(in[p*32 + lane]); }
    const half4 v = half4(res/total/(1 + exp(-float4(gate[h*32 + lane])))); out[h*32 + lane] = v;
    if (SUMS) { const float s = simd_sum(dot(float4(v), float4(1))); if (lane == 0) part[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup); if (lane == 0 && sg == 0) { sums[at.x*16 + at.y] = part[0] + part[1]; factor[at.x] = 1; } }
}
template [[host_name("mu_prompt_gate")]] kernel decltype(mu_prompt_gate<false>) mu_prompt_gate<false>; template [[host_name("mu_prompt_gate_sums")]] kernel decltype(mu_prompt_gate<true>) mu_prompt_gate<true>;
// Joins the parts of a row and head and multiplies by its gate. In FP16 with the sum of each 256 values, as the output product wants it. Groups: rows x pairs of heads, two SIMD groups each
kernel void mu_gate(device const half4 * in [[buffer(1)]], device const float * ends [[buffer(2)]], device const float4 * gate [[buffer(3)]], device half4 * out [[buffer(4)]], device float * factor [[buffer(5)]], device float * sums [[buffer(6)]], constant int & parts [[buffer(30)]],
        ushort2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[2]; const int h = at.x*32 + at.y*2 + sg; float total = 0; float4 res = 0;
    for (int p = h*parts; p < (h + 1)*parts; ++p) { total += ends[p]; res += ends[p]*float4(in[p*32 + lane]); }
    const half4 v = half4(res/total/(1 + exp(-gate[h*32 + lane]))); out[h*32 + lane] = v; const float s = simd_sum(dot(float4(v), float4(1))); if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup); if (lane == 0 && sg == 0) { sums[at.x*16 + at.y] = part[0] + part[1]; factor[at.x] = 1; }
}
// muse.join: norm of what is owed, add, norm for the coming part. HALF: also in FP16, with a factor of 1 and the sum of each 256 values. Groups: rows, 26 SIMD groups each
template<bool HALF> kernel void mu_sum(device const float4 * owed [[buffer(1)]], device const float4 * post [[buffer(2)]], device const float4 * stream [[buffer(3)]], device const float4 * norm [[buffer(4)]], device float4 * added [[buffer(5)]], device float4 * input [[buffer(6)]],
        device half4 * input16 [[buffer(7)]], device float * factor [[buffer(8)]], device float * sums [[buffer(9)]],
        uint r [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[52]; owed += r*1664; stream += r*1664; added += r*1664; input += r*1664;
    const float4 o[2] = {owed[id], owed[id + 832]}; float s = simd_sum(dot(o[0], o[0]) + dot(o[1], o[1])); if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup); const float f = 1/sqrt(simd_sum(lane < 26 ? part[lane] : 0)/6656 + 1e-8f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 v[2]; MU_UNROLL (short i = 0; i < 2; ++i) { v[i] = stream[id + i*832] + o[i]*f*post[id + i*832]; added[id + i*832] = v[i]; } s = simd_sum(dot(v[0], v[0]) + dot(v[1], v[1])); if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup); const float h = 1/sqrt(simd_sum(lane < 26 ? part[lane] : 0)/6656 + MU_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    MU_UNROLL (short i = 0; i < 2; ++i) { const float4 x = v[i]*h*norm[id + i*832]; input[id + i*832] = x; if (HALF) { const half4 y = half4(x); input16[r*1664 + id + i*832] = y; const float z = simd_sum(dot(float4(y), float4(1))); if (lane == 0) part[i*26 + sg] = z; } }
    if (HALF) { threadgroup_barrier(mem_flags::mem_threadgroup); if (id < 26) sums[r*26 + id] = part[2*id] + part[2*id + 1]; if (id == 0) factor[r] = 1; }
}
template [[host_name("mu_sum")]] kernel decltype(mu_sum<false>) mu_sum<false>; template [[host_name("mu_sum_half")]] kernel decltype(mu_sum<true>) mu_sum<true>;
