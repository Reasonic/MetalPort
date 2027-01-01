// Muse's prompts from about 65 tokens on: kernels for many rows, written for the GPU of an M1 to M4 (matrix tiles of 8 x 8). Fast mode only.
// How they follow each other is in long.mm. The large weights are in the order q4.tiles16, on a chip with a matrix unit in q4.rows32 (kernels with _32 at the end),
// the embedding's as in the file. The attention itself is in attention.metal. Inputs of a product lie in tiles:
// [64 tokens][columns/8][token][8 columns], in FP16.
#include "unpack.metalh"
#include "q4_tiles16.metalh"
struct Long { int K, M, N, row, pitch, first, window; float pre, post; };       // where weights are read, pitch is the number of all their outputs
// q4_rows32.mm describes this order.
struct Rows32 {
    device const uchar * w;
    uint blocks;                    // inputs/256
    Rows32(device const uchar * w, uint inputs, uint) : w(w), blocks(inputs/256) {}
    device const uchar * place(uint m, uint b) const { return w + ulong(m*blocks + b)*4224; }      // outputs m*32 to m*32 + 31, inputs b*256 to b*256 + 255
    // scale and minimum: weight = scale*code - minimum
    float2 scales(uint row, uint b) const { const float2 p = float2(((device const half2 *) (place(row/32, b) + 4096))[row%32]); return float2(p.x, 7.5f*p.x - p.y); }
    // the codes of 4 neighbours among 64 inputs, and of those 32 behind them. four: in fours, row: one of all
    uint word(uint row, uint four) const { const uint k = four%64; return ((device const uint *) (place(row/32, four/64) + k/16*1024 + row%32*32))[k%8]; }
    uint code(uint row, uint column) const { const uint v = place(row/32, column/256)[column%256/64*1024 + row%32*32 + column%32]; return column%64 < 32 ? v & 15 : v >> 4; }
};
// The same for q4.tiles16.
struct Tiles {
    Tiles16 w;
    uint blocks;
    Tiles(device const uchar * from, uint inputs, uint outputs) : w(from, inputs, outputs), blocks(inputs/256) {}
    device const uint4 * tile(uint m, uint b) const { return w.tile(m, b); }
    float2 scales(uint row, uint b) const { return float2(w.pair(row, b)); }
    uint code(uint row, uint column) const { return w.code(row, column); }
};
#define UNROLL _Pragma("clang loop unroll(full)") for

// The codes of a word of q4.tiles16: eight neighbouring columns of one row.
static inline uint4 first4(uint word) { return uint4(word, word >> 4, word >> 8, word >> 12) & 15; }
static inline uint4 last4(uint word) { return uint4(word >> 16, word >> 20, word >> 24, word >> 28) & 15; }
static inline device half4 * tile(device half * to, int K, uint token, int column) {
    return (device half4 *) (to + ulong(token/64)*64*K + column/8*512 + token%64*8 + column%8);
}

// The stream of a prompt: each token's row of the table, normed. One SIMD group for a token.
kernel void long_embed(constant Long & a [[buffer(30)]], device const uint * ids [[buffer(1)]], device const uchar * table [[buffer(2)]], device float * stream [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    table += ulong(ids[n])*Q4_K::bytes(a.K);
    float v[32], sum = 0;
    for (int c = lane; c < a.K/32; c += 32) { Q4_K::get(table, c, v); for (short i = 0; i < 32; ++i) sum += v[i]*v[i]; }
    const float scale = 1/sqrt(simd_sum(sum)/a.K + a.pre);
    for (int c = lane; c < a.K/32; c += 32) { Q4_K::get(table, c, v); for (short i = 0; i < 32; ++i) stream[ulong(n)*a.K + 32*c + i] = v[i]*scale; }
}

// Adds what the last part owes, and norms the sum for the next one. One SIMD group for a token. The first join of a prompt has nothing to add.
template<bool FIRST>
kernel void long_join(constant Long & a [[buffer(30)]], device const float4 * stream [[buffer(1)]], device const float4 * owed [[buffer(2)]], device const float4 * post [[buffer(3)]],
        device const float4 * norm [[buffer(4)]], device float4 * added [[buffer(5)]], device half * tiles [[buffer(6)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int fours = a.K/4;
    stream += ulong(n)*fours; owed += ulong(n)*fours; added += ulong(n)*fours;
    float scale = 0, sum = 0;
    if (!FIRST) {
        for (int i = lane; i < fours; i += 32) sum += length_squared(owed[i]);
        scale = 1/sqrt(simd_sum(sum)/a.K + a.post);
    }
    sum = 0;
    for (int i = lane; i < fours; i += 32) {
        float4 v = stream[i];
        if (!FIRST) v += owed[i]*scale*post[i];
        added[i] = v;
        sum += length_squared(v);
    }
    scale = 1/sqrt(simd_sum(sum)/a.K + a.pre);
    for (int i = lane; i < fours; i += 32) *tile(tiles, a.K, n, 4*i) = half4(added[i]*scale*norm[i]);
}
template [[host_name("long_join")]] kernel decltype(long_join<false>) long_join<false>;
template [[host_name("long_join_first")]] kernel decltype(long_join<true>) long_join<true>;

// Rows of the stream as they are, for the draft. Groups: rows
kernel void long_taken(constant Long & a [[buffer(30)]], device const float4 * stream [[buffer(1)]], device float4 * to [[buffer(2)]], uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int i = lane; i < a.K/4; i += 32) to[ulong(n)*(a.K/4) + i] = stream[ulong(n)*(a.K/4) + i];
}

// Weights as FP16 in tiles: [32 rows][columns/8][row][8 columns]. One SIMD group for 16 rows x 256 columns. A word has eight neighbours of a row, which are written together.
kernel void long_unpack(constant Long & a [[buffer(30)]], device const uchar * w [[buffer(1)]], device half4 * out [[buffer(2)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const Tiles from(w, a.K, a.pitch);
    const int fm = fm_of(lane), octet = tg.x*32 + fn_of(lane)/2;
    UNROLL (short c = 0; c < 4; ++c) {
        const uint4 q = (from.tile(a.row/16 + tg.y, tg.x) + lane)[32*c];
        UNROLL (short i = 0; i < 4; ++i) {
            const int row = tg.y*16 + i/2*8 + fm;
            const float2 pair = from.scales(a.row + row, tg.x);
            device half4 * to = out + ulong(row/32)*(8*a.K) + (octet + 8*c + i%2*4)*64 + row%32*2;
            to[0] = half4(pair.x*float4(first4(q[i])) - pair.y);
            to[1] = half4(pair.x*float4(last4(q[i])) - pair.y);
        }
    }
}

template<typename OUT> static inline simdgroup_matrix<OUT, 8, 8> as(simdgroup_float8x8 m) {
    simdgroup_matrix<OUT, 8, 8> to;
    UNROLL (short e = 0; e < 2; ++e) to.thread_elements()[e] = OUT(m.thread_elements()[e]);
    return to;
}
// 64 tokens x 32 rows for a SIMD group: [tokens][pitch].
template<typename OUT>
kernel void long_product(constant Long & a [[buffer(30)]], device const half * w [[buffer(1)]], device const half * x [[buffer(2)]], device OUT * out [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 sum[32];
    UNROLL (short i = 0; i < 32; ++i) sum[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    w += ulong(tg.y)*32*a.K; x += ulong(tg.x)*64*a.K;
    for (int k = 0; k < a.K; k += 8, w += 256, x += 512) {
        simdgroup_half8x8 ws[4], xs[8];
        UNROLL (short i = 0; i < 4; ++i) simdgroup_load(ws[i], w + 64*i, 8, 0, true);
        UNROLL (short i = 0; i < 8; ++i) simdgroup_load(xs[i], x + 64*i, 8, 0, false);
        UNROLL (short i = 0; i < 32; ++i) simdgroup_multiply_accumulate(sum[i], xs[i/4], ws[i%4], sum[i]);
    }
    out += ulong(tg.x)*64*a.pitch + tg.y*32;
    UNROLL (short i = 0; i < 32; ++i) simdgroup_store(as<OUT>(sum[i]), out + 8*(i%4) + ulong(8)*a.pitch*(i/4), a.pitch, 0, false);
}
template [[host_name("long_product")]] kernel decltype(long_product<float>) long_product<float>;
template [[host_name("long_product_half")]] kernel decltype(long_product<half>) long_product<half>;

// The attention's gate, and the input of its output product. One SIMD group for a token.
kernel void long_gate(constant Long & a [[buffer(30)]], device const half4 * x [[buffer(1)]], device const half4 * gate [[buffer(2)]], device half * tiles [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    x += ulong(n)*(a.K/4); gate += ulong(n)*(a.K/4);
    for (int i = lane; i < a.K/4; i += 32) *tile(tiles, a.K, n, 4*i) = half4(float4(x[i])/(1 + exp(-float4(gate[i]))));
}

// SwiGLU of the first a.M rows, [token][pitch], into the tiles of the last product's inputs.
kernel void long_glu(constant Long & a [[buffer(30)]], device const float4 * up [[buffer(1)]], device const float4 * gate [[buffer(2)]], device half * tiles [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    up += ulong(n)*(a.pitch/4); gate += ulong(n)*(a.pitch/4);
    for (int i = lane; i < a.M/4; i += 32) *tile(tiles, a.K, n, 4*i) = half4(clamp(gate[i]/(1 + exp(-gate[i]))*up[i], -65000.f, 65000.f));
}

// The output table for a few tokens: one SIMD group for 16 rows of the table and one token. Inputs in tiles, a.row is the first token.
kernel void long_table(constant Long & a [[buffer(30)]], device const uchar * table [[buffer(1)]], device const half * tiles [[buffer(2)]], device float * scores [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const Tiles from(table, a.K, a.pitch);
    const short fm = fm_of(lane);
    float sum[2] = {};
    for (int b = 0; b < from.blocks; ++b) {
        UNROLL (short c = 0; c < 4; ++c) {
            const uint4 q = (from.tile(tg.x, b) + lane)[32*c];
            UNROLL (short i = 0; i < 4; ++i) {
                device const half4 * x = (device const half4 *) tile((device half *) tiles, a.K, a.row + tg.y, b*256 + c*64 + i%2*32 + fn_of(lane)*4);
                const float4 x0 = float4(x[0]), x1 = float4(x[1]);
                const float2 pair = from.scales(tg.x*16 + i/2*8 + fm, b);
                sum[i/2] += pair.x*(dot(float4(first4(q[i])), x0) + dot(float4(last4(q[i])), x1)) - pair.y*dot(x0 + x1, float4(1));
            }
        }
    }
    for (short r = 0; r < 16; ++r) {
        const float y = simd_sum(r%8 == fm ? sum[r/8] : 0.f);
        if (lane == 0) scores[ulong(tg.y)*a.pitch + tg.x*16 + r] = 20*tanh(y*(0.1961161345243454f/20));
    }
}

// One row of the table for a lane's 64 of every 256 inputs: lanes 0 to 15 have the first half of the codes, 16 to 31 the second.
kernel void long_table_32(constant Long & a [[buffer(30)]], device const uchar * table [[buffer(1)]], device const half * tiles [[buffer(2)]], device float * scores [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const Rows32 from(table, a.K, a.pitch);
    const uint row = tg.x*16 + lane%16;
    float sum = 0;
    for (uint b = 0; b < from.blocks; ++b) {
        const float2 pair = from.scales(row, b);
        UNROLL (short c = 0; c < 2; ++c) UNROLL (short k = 0; k < 8; ++k) {
            const int four = b*64 + (lane/16*2 + c)*16 + k;
            const uint word = from.word(row, four);
            const float4 x0 = float4(*tile((device half *) tiles, a.K, a.row + tg.y, 4*four)), x1 = float4(*tile((device half *) tiles, a.K, a.row + tg.y, 4*four + 32));
            sum += pair.x*(dot(float4(as_type<uchar4>(word & 0x0f0f0f0fu)), x0) + dot(float4(as_type<uchar4>(word >> 4 & 0x0f0f0f0fu)), x1)) - pair.y*dot(x0 + x1, float4(1));
        }
    }
    const float y = sum + simd_shuffle_xor(sum, 16);
    if (lane < 16) scores[ulong(tg.y)*a.pitch + row] = 20*tanh(y*(0.1961161345243454f/20));
}

// Products that other units of the chip share: INT8 inputs x INT8 weights, whole sums. One scale for a token, one for a row, and the columns with the largest
// inputs are taken out and calculated here in FP16: 64 for all tokens of a piece, or 128 for each 128 tokens where there are more than 8,192 columns.
// Columns keep their natural order. What is rounded: inputs and weights to 8 bits, whole sums to FP16. The measured effects are in docs.
struct Part { int K, M, N, most, group, row, pitch; };      // pitch: of the result, or all outputs of the weights.
// M rows from `row` on, N tokens, `group` tokens with one list of columns
constant uint NONE = 0xffffffff;

static inline device const half4 * tile(device const half * from, int K, uint token, int column) {
    return (device const half4 *) (from + ulong(token/64)*64*K + column/8*512 + token%64*8 + column%8);
}
// A weight's INT8 value from its code is (code*x + y)/256 - 128: x and y from the scale and the minimum of its 256 columns, and 256/(the row's INT8 step).
static inline ushort2 pace(float2 pair, float to_codes) { const float2 p = pair*to_codes; return ushort2(ushort(rint(p.x)), ushort(rint(128*256 + 128 - p.y))); }
static inline char4 to_int8(ushort4 codes, ushort2 p) { return as_type<char4>(uchar4((codes*p.x + p.y) >> 8) ^ uchar4(128)); }

// 1/length of each token. One SIMD group for a token.
kernel void long_sizes(constant Part & a [[buffer(30)]], device const half * tiles [[buffer(1)]], device float * sizes [[buffer(2)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float total = 0;
    for (int c = 4*lane; c < a.K; c += 128) total += length_squared(float4(*tile(tiles, a.K, n, c)));
    const float all = simd_sum(total);
    if (lane == 0) sizes[n] = all > 1e-30f ? 1/sqrt(all) : 0;
}
// The largest share of each column in 128 tokens, in classes of 1/32 of a power of two. One SIMD group for 256 columns.
kernel void long_peaks(constant Part & a [[buffer(30)]], device const half * tiles [[buffer(1)]], device const float * sizes [[buffer(2)]], device ushort * classes [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int first = tg.y*128, tokens = min(128, a.N - first), column = tg.x*256 + 8*lane;
    float4 low = 0, high = 0;
    for (int n = first; n < first + tokens; ++n) {
        device const half4 * x = tile(tiles, a.K, n, column);
        low = max(low, abs(float4(x[0]))*sizes[n]);
        high = max(high, abs(float4(x[1]))*sizes[n]);
    }
    device ushort4 * to = (device ushort4 *) (classes + ulong(tg.y)*a.K + column);
    to[0] = ushort4(clamp(floor(log2(max(low,  1e-30f))*32) + 320, 0.f, 511.f));
    to[1] = ushort4(clamp(floor(log2(max(high, 1e-30f))*32) + 320, 0.f, 511.f));
}
// One list for all tokens: each column's highest class, in place of the first 128 tokens'.
kernel void long_widest(constant Part & a [[buffer(30)]], device ushort4 * classes [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    ushort4 top = 0;
    for (int t = 0; t < (a.N + 127)/128; ++t) top = max(top, classes[ulong(t)*(a.K/4) + at]);
    classes[at] = top;
}
// The columns of the highest classes, as many whole classes as fit. bits: one for each column. One SIMD group for a list.
kernel void long_pick(constant Part & a [[buffer(30)]], device const ushort * classes [[buffer(1)]], device uint * bits [[buffer(2)]], device uint * list [[buffer(3)]],
        uint t [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint counts[512];
    const int lines = a.K/32;
    classes += ulong(t)*a.K; bits += ulong(t)*lines; list += ulong(t)*a.most;
    for (int i = lane; i < 512; i += 32) atomic_store_explicit(&counts[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < lines; ++i) atomic_fetch_add_explicit(&counts[classes[32*i + lane]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint limit = 512, total = 0;
    while (limit > 0) {
        const uint more = atomic_load_explicit(&counts[limit - 1], memory_order_relaxed);
        if (total + more > uint(a.most)) break;
        total += more;
        --limit;
    }
    uint at = 0;
    for (int i = 0; i < lines; ++i) {
        const uint mine = classes[32*i + lane] >= limit ? 1 : 0, line = simd_or(mine << lane), to = at + simd_prefix_exclusive_sum(mine);
        if (lane == 0) bits[i] = line;
        if (mine) list[to] = 32*i + lane;
        at += simd_sum(mine);
    }
    for (uint i = (at + 31 - lane)/32*32 + lane; i < uint(a.most); i += 32) list[i] = NONE;
}
static inline float4 left(device const half * tiles, device const uint * bits, int K, uint n, int c) {       // four columns from c on, without those taken out
    return select(float4(*tile(tiles, K, n, c)), float4(0), bool4(uint4(bits[c/32] >> (c%32)) & uint4(1, 2, 4, 8)));
}
static inline float taken(device const half * tiles, int K, uint n, uint c) { return ((device const half *) tile(tiles, K, n, c/4*4))[c%4]; }
// INT8 inputs without the columns taken out, those columns in FP16, and steps: the size of one INT8 step, and of the largest value taken out.
// codes: [token][K]. panels: the same bytes as the processor reads them, [16 tokens][K/4][token][4 columns], if PANELS. One SIMD group for a token.
template<bool PANELS>
kernel void long_codes(constant Part & a [[buffer(30)]], device const half * tiles [[buffer(1)]], device const uint * bits [[buffer(2)]], device const uint * list [[buffer(3)]],
        device char4 * codes [[buffer(4)]], device half * large [[buffer(5)]], device float2 * steps [[buffer(6)]], device char4 * panels [[buffer(7)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    bits += ulong(n/a.group)*(a.K/32); list += ulong(n/a.group)*a.most;
    large += ulong(n)*a.most;
    float top = 0, peak = 0;
    for (int c = 4*lane; c < a.K; c += 128) { const float4 v = abs(left(tiles, bits, a.K, n, c)); top = max(top, max(max(v.x, v.y), max(v.z, v.w))); }
    const float step = max(simd_max(top), 1e-30f)/127, scale = 1/step;
    for (int c = 4*lane; c < a.K; c += 128) {
        const char4 v = char4(clamp(rint(left(tiles, bits, a.K, n, c)*scale), -127.f, 127.f));
        codes[(ulong(n)*a.K + c)/4] = v;
        if (PANELS) panels[ulong(n/16)*4*a.K + c/4*16 + n%16] = v;
    }
    for (int i = lane; i < a.most; i += 32) if (list[i] != NONE) peak = max(peak, abs(taken(tiles, a.K, n, list[i])));
    peak = max(simd_max(peak), 1e-30f);
    for (int i = lane; i < a.most; i += 32) large[i] = list[i] == NONE ? half(0) : half(taken(tiles, a.K, n, list[i])/peak);
    if (lane == 0) steps[n] = float2(step, peak);
}
template [[host_name("long_codes")]] kernel decltype(long_codes<false>) long_codes<false>;
template [[host_name("long_codes_panels")]] kernel decltype(long_codes<true>) long_codes<true>;

// INT8 weights: [row][K], or for the processor [16 rows][K/4][row][4 columns]. scales: a row's, from the loader. One SIMD group for 16 rows x 256 columns.
template<bool PANELS>
kernel void long_rows(constant Part & a [[buffer(30)]], device const uchar * w [[buffer(1)]], device const float * scales [[buffer(2)]], device char4 * out [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const Tiles from(w, a.K, a.pitch);
    const int fm = fm_of(lane), four = tg.x*64 + fn_of(lane);       // columns in fours
    out += ulong(tg.y)*4*a.K;
    UNROLL (short t = 0; t < 2; ++t) {
        const short row = 8*t + fm;
        const ushort2 p = pace(from.scales(a.row + tg.y*16 + row, tg.x), 256/scales[a.row + tg.y*16 + row]);
        UNROLL (short c = 0; c < 4; ++c) {
            const uint4 q = (from.tile(a.row/16 + tg.y, tg.x) + lane)[32*c];
            UNROLL (short h = 0; h < 2; ++h) {
                const int column = four + 16*c + 8*h;
                const char4 v0 = to_int8(ushort4(first4(q[2*t + h])), p), v1 = to_int8(ushort4(last4(q[2*t + h])), p);
                if (PANELS) { out[column*16 + row] = v0; out[(column + 1)*16 + row] = v1; }
                else { out[row*(a.K/4) + column] = v0; out[row*(a.K/4) + column + 1] = v1; }
            }
        }
    }
}
template [[host_name("long_rows")]] kernel decltype(long_rows<false>) long_rows<false>;
template [[host_name("long_rows_panels")]] kernel decltype(long_rows<true>) long_rows<true>;

// The same from q4.rows32: a lane has 128 columns of one row.
template<bool PANELS>
kernel void long_rows_32(constant Part & a [[buffer(30)]], device const uchar * w [[buffer(1)]], device const float * scales [[buffer(2)]], device char4 * out [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const Rows32 from(w, a.K, a.pitch);
    const uint row = lane%16, all = a.row + tg.y*16 + row;
    const ushort2 p = pace(from.scales(all, tg.x), 256/scales[all]);
    out += ulong(tg.y)*4*a.K;
    UNROLL (short c = 0; c < 2; ++c) UNROLL (short k = 0; k < 8; ++k) {
        const int four = tg.x*64 + (lane/16*2 + c)*16 + k;
        const uint word = from.word(all, four);
        const char4 v0 = to_int8(ushort4(as_type<uchar4>(word & 0x0f0f0f0fu)), p), v1 = to_int8(ushort4(as_type<uchar4>(word >> 4 & 0x0f0f0f0fu)), p);
        if (PANELS) { out[four*16 + row] = v0; out[(four + 8)*16 + row] = v1; }
        else { out[row*(a.K/4) + four] = v0; out[row*(a.K/4) + four + 8] = v1; }
    }
}
template [[host_name("long_rows_32")]] kernel decltype(long_rows_32<false>) long_rows_32<false>;
template [[host_name("long_rows_panels_32")]] kernel decltype(long_rows_32<true>) long_rows_32<true>;

// The INT8 weights of the columns taken out: [list][row][most]. One SIMD group for a row.
template<typename FROM>
kernel void long_apart(constant Part & a [[buffer(30)]], device const uchar * w [[buffer(1)]], device const uint * list [[buffer(2)]], device const float * scales [[buffer(3)]],
        device half * out [[buffer(4)]], uint m [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const FROM from(w, a.K, a.pitch);
    const uint row = a.row + m;
    const float to_codes = 256/scales[row];
    for (int t = 0; t < (a.N + a.group - 1)/a.group; ++t) for (int i = lane; i < a.most; i += 32) {
        const uint c = list[t*a.most + i];
        half v = 0;
        if (c != NONE) v = half(to_int8(ushort4(from.code(row, c)), pace(from.scales(row, c/256), to_codes)).x);
        out[(ulong(t)*a.M + m)*a.most + i] = v;
    }
}
template [[host_name("long_apart")]] kernel decltype(long_apart<Tiles>) long_apart<Tiles>;
template [[host_name("long_apart_32")]] kernel decltype(long_apart<Rows32>) long_apart<Rows32>;

// 64 tokens x 32 rows of the large columns, for the two kernels below: [token][32] in few.
static inline void large_part(constant Part & a, device const half * apart, device const half * large, threadgroup float * few) {
    simdgroup_float8x8 sum[32];
    UNROLL (short i = 0; i < 32; ++i) sum[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (int k = 0; k < a.most; k += 8) {
        simdgroup_half8x8 ws[4], xs[8];
        UNROLL (short i = 0; i < 4; ++i) simdgroup_load(ws[i], apart + i*8*a.most + k, a.most, 0, true);
        UNROLL (short i = 0; i < 8; ++i) simdgroup_load(xs[i], large + i*8*a.most + k, a.most, 0, false);
        UNROLL (short i = 0; i < 32; ++i) simdgroup_multiply_accumulate(sum[i], xs[i/4], ws[i%4], sum[i]);
    }
    UNROLL (short i = 0; i < 32; ++i) simdgroup_store(sum[i], few + 8*(i%4) + 256*(i/4), 32, 0, false);
}
// Whole sums [token][M] and the large columns together: [token][pitch], from row a.row on.
kernel void long_add(constant Part & a [[buffer(30)]], device const half * apart [[buffer(1)]], device const half * large [[buffer(2)]], device const float2 * steps [[buffer(3)]],
        device const float4 * scales [[buffer(4)]], device const half4 * sums [[buffer(5)]], device float4 * out [[buffer(6)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float few[2048];
    const int row = tg.y*32, token = tg.x*64;
    large_part(a, apart + (ulong(token/a.group)*a.M + row)*a.most, large + ulong(token)*a.most, few);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int four = lane%8;            // a lane has four neighbouring rows for 16 tokens
    const float4 scale = scales[(a.row + row)/4 + four];
    for (short t = lane/8; t < 64; t += 4) {
        const ulong n = token + t;
        if (int(n) >= a.N) break;
        out[(n*a.pitch + a.row + row)/4 + four] = (float4(sums[(n*a.M + row)/4 + four])*32768*steps[n].x + ((threadgroup const float4 *) (few + 32*t))[four]*steps[n].y)*scale;
    }
}
// SwiGLU from the whole sums of both products, straight into the tiles of the last product's inputs.
kernel void long_glu_add(constant Part & a [[buffer(30)]], device const half * apart_up [[buffer(1)]], device const half * apart_gate [[buffer(2)]], device const half * large [[buffer(3)]],
        device const float2 * steps [[buffer(4)]], device const float4 * scales_up [[buffer(5)]], device const float4 * scales_gate [[buffer(6)]],
        device const half4 * sums_up [[buffer(7)]], device const half4 * sums_gate [[buffer(8)]], device half * tiles [[buffer(9)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float few[4096];
    const int row = tg.y*32, token = tg.x*64;
    large_part(a, apart_up   + (ulong(token/a.group)*a.M + row)*a.most, large + ulong(token)*a.most, few);      // in turns: both at once don't fit into the registers
    large_part(a, apart_gate + (ulong(token/a.group)*a.M + row)*a.most, large + ulong(token)*a.most, few + 2048);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int four = lane%8;
    const float4 su = scales_up[(a.row + row)/4 + four], sg = scales_gate[(a.row + row)/4 + four];
    for (short t = lane/8; t < 64; t += 4) {
        const ulong n = token + t;
        if (int(n) >= a.N) break;
        const ulong at = (n*a.M + row)/4 + four;
        const float4 u = (float4(sums_up[at])*32768*steps[n].x + ((threadgroup const float4 *) (few + 32*t))[four]*steps[n].y)*su;
        const float4 g = (float4(sums_gate[at])*32768*steps[n].x + ((threadgroup const float4 *) (few + 2048 + 32*t))[four]*steps[n].y)*sg;
        *tile(tiles, a.pitch, n, a.row + row + 4*four) = half4(clamp(g/(1 + exp(-g))*u, -65000.f, 65000.f));
    }
}
