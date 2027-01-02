// Qwen4's experts for a piece of a prompt, 17 to 1,024 rows, fast only. The steps are in experts_long.mm, the ones for checks in experts.metal.
//
// A piece's rows are sorted by expert. An expert multiplies its rows in tiles of 8, 16, 24 or 32, so that its weights are unpacked once for all of a tile: at 256 rows a layer uses about 131 of its 256
// experts, with 16 rows each, and some of them get nearly every row (counted in three texts). The chip makes the tiles and says itself how many groups the next steps need.
// A piece gives the same bits each time: rows are sorted by their number. Another length may give others.
//
// Products are of FP16 numbers, sums are FP32. Inputs are divided by 16, the values between the two steps by 256.
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
constant int PLACES = 1024*8, WORDS = 32, TILES = 512;      // most places of a piece, words of a bit mask of its rows, and most tiles of one size
template<typename V> inline V silu(V v) { return v/(1.0f + exp(-v)); }

// What a lane has of an 8x8 matrix: row fm, columns fn and fn + 1. And the lane that has a place
inline short fm_of(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short fn_of(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }
inline ushort lane_of(ushort m, ushort n) { return ((m & 3) << 1) | ((m & 4) << 2) | ((n >> 1) & 1) | ((n & 4) << 1); }

// A tile: n rows of one expert, in the sorted order from `at` on. Slot s belongs to row `row[s]` of the piece, and place p (row*8 + k) has slot `slot[p]`.
struct Tile { uint expert, at, n; };
// Sizes of tiles: 0 to 3 for 8, 16, 24 and 32 rows, 4 for 1 or 2.
struct Sorted { uint glu[5][3], down[5][3]; Tile tile[5][TILES]; uint row[PLACES], slot[PLACES]; };       // groups first: of each size of tile, for both products

// ---------------------------------------------------------------- choice and order
// The 8 best of 256 for each row, a SIMD group a row, best first. Shares: softmax over the chosen ones.
kernel void experts_long_choice(constant Check & c [[buffer(0)]], device const float * logits [[buffer(1)]], device uint * chosen [[buffer(2)]], device float * share [[buffer(3)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort simds [[simdgroups_per_threadgroup]]) {
    const uint t = g*simds + sg; if (t >= c.rows) return;
    float v[8], best[8]; uint id[8]; FOR_UNROLL (short i = 0; i < 8; ++i) v[i] = logits[t*256 + i*32 + lane];
    FOR_UNROLL (short k = 0; k < 8; ++k) {
        float top = v[0]; short at = 0; FOR_UNROLL (short i = 1; i < 8; ++i) if (v[i] > top) { top = v[i]; at = i; }
        best[k] = simd_max(top); const ushort owner = simd_min(top == best[k] ? lane : ushort(32));
        id[k] = owner == 32 ? uint(k) : simd_max(lane == owner ? uint(at*32 + lane) : 0u);       // 32: nothing but NaN. Then any valid number will do
        if (lane == owner) v[at] = -INFINITY;
    }
    if (lane >= 8) return;
    float sum = 0; FOR_UNROLL (short k = 0; k < 8; ++k) sum += exp(best[k] - best[0]);
    chosen[t*8 + lane] = id[lane]; share[t*8 + lane] = exp(best[lane] - best[0])/sum;
}

// One thread group of 256, a thread for each expert. A row takes an expert at most once, so a mask of rows for each expert says everything.
kernel void experts_long_sort(constant Check & c [[buffer(0)]], device const uint * chosen [[buffer(1)]], device Sorted & to [[buffer(2)]], device atomic_uint * users [[buffer(3)]], constant uint & sizes [[buffer(30)]],
        ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint first[256], sums[8][6];          // users: [256][WORDS], more than a thread group's memory holds
    const uint places = c.rows*8; const auto relaxed = memory_order_relaxed;
    FOR_UNROLL (short i = 0; i < WORDS; ++i) atomic_store_explicit(&users[id*WORDS + i], 0, relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    for (uint p = id; p < places; p += 256) atomic_fetch_or_explicit(&users[chosen[p]*WORDS + p/256], 1u << p/8%32, relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    uint n = 0; FOR_UNROLL (short i = 0; i < WORDS; ++i) n += popcount(atomic_load_explicit(&users[id*WORDS + i], relaxed));
    // what this expert adds to each list: its slots, a tile of 8, 16 or 24, tiles of 32, and a small one for 1 or 2 rows that are left. Then where its own begin.
    // sizes: bit 0 for small tiles, bit i for tiles of 8*i rows, bit 4 is always set. From bit 8 and from bit 16 on: thread groups of a tile, for glu and for down
    const uint few = (sizes & 1) && n%8 && n%8 <= 2 ? n%8 : 0, large = n - few;
    uint rest = (large%32 + 7)/8; while (rest && !(sizes >> rest & 1)) ++rest;
    uint mine[6] = {n, uint(rest == 1), uint(rest == 2), uint(rest == 3), large/32 + uint(rest == 4), uint(few > 0)}, at[6];
    FOR_UNROLL (short i = 0; i < 6; ++i) { at[i] = simd_prefix_exclusive_sum(mine[i]); const uint all = simd_sum(mine[i]); if (!lane) sums[sg][i] = all; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total[6]; FOR_UNROLL (short i = 0; i < 6; ++i) { total[i] = 0; FOR_UNROLL (short s = 0; s < 8; ++s) { if (s < sg) at[i] += sums[s][i]; total[i] += sums[s][i]; } }
    first[id] = at[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = id; p < places; p += 256) {
        const uint e = chosen[p], r = p/8; uint s = first[e] + popcount(atomic_load_explicit(&users[e*WORDS + r/32], relaxed) & ((1u << r%32) - 1));
        for (uint i = 0; i < r/32; ++i) s += popcount(atomic_load_explicit(&users[e*WORDS + i], relaxed));
        to.slot[p] = s; to.row[s] = r;
    }
    for (uint i = 0; i < large/32; ++i) to.tile[3][at[4] + i] = Tile{id, at[0] + i*32, 32};
    if (rest) to.tile[rest - 1][at[rest] + (rest == 4 ? large/32 : 0)] = Tile{id, at[0] + large/32*32, large%32};
    if (few) to.tile[4][at[5]] = Tile{id, at[0] + large, few};
    if (id < 5) {
        to.glu[id][0] = id < 4 ? sizes >> 8 & 255 : 16; to.down[id][0] = id < 4 ? sizes >> 16 : 32; to.glu[id][1] = total[id + 1]; to.down[id][1] = total[id + 1]; to.glu[id][2] = 1; to.down[id][2] = 1;
    }
}

// ---------------------------------------------------------------- router
// FP32, 2048 -> 256, and the shared expert's gate. 8*RT rows, tile after tile. A thread group has 8 outputs, each SIMD group an eighth of the inputs. The last group has the gate.
template<short RT> kernel void experts_long_router(constant Check & c [[buffer(0)]], device const float * w [[buffer(1)]], device const float * shared [[buffer(2)]], device const half4 * x [[buffer(3)]], device float * out [[buffer(4)]],
        device float * gate [[buffer(5)]], constant uint & start [[buffer(30)]], uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8][RT*64]; const uint from = start + g.y*8*RT; const short fm = fm_of(lane), fn = fn_of(lane);
    if (g.x == 32) {
        device const float4 * s = (device const float4 *) shared + sg*64;
        for (short t = 0; t < 8*RT; ++t) { device const half4 * y = x + (from + t)*512 + sg*64; const float v = simd_sum(dot(s[lane], float4(y[lane])) + dot(s[lane + 32], float4(y[lane + 32]))); if (!lane) part[sg][t] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint t = sg*32 + lane; if (t >= 8*RT || from + t >= c.rows) return;
        float v = 0; FOR_UNROLL (short k = 0; k < 8; ++k) v += part[k][t];
        gate[from + t] = v; return;
    }
    device const half4 * in[RT][2]; FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) in[r][e] = x + (from + 8*r + fn + e)*512 + sg*64 + fm;
    device const float4 * a = (device const float4 *) (w + (g.x*8 + fm)*2048 + sg*256 + 4*fn);
    simdgroup_float8x8 m[RT]; FOR_UNROLL (short r = 0; r < RT; ++r) m[r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (short b = 0; b < 8; ++b) {             // 32 inputs: matrix s has inputs s, s + 4, ... s + 28
        const float4 p = a[8*b], q = a[8*b + 1]; simdgroup_float8x8 y[RT][4];
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) { const float4 v = float4(in[r][e][8*b]); FOR_UNROLL (short s = 0; s < 4; ++s) y[r][s].thread_elements()[e] = v[s]; }
        FOR_UNROLL (short s = 0; s < 4; ++s) { simdgroup_float8x8 k; k.thread_elements()[0] = p[s]; k.thread_elements()[1] = q[s]; FOR_UNROLL (short r = 0; r < RT; ++r) simdgroup_multiply_accumulate(m[r], k, y[r][s], m[r]); }
    }
    FOR_UNROLL (short r = 0; r < RT; ++r) simdgroup_store(m[r], part[sg] + 64*r, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = sg*32 + lane; i < 64*RT; i += 256) {
        float v = 0; FOR_UNROLL (short k = 0; k < 8; ++k) v += part[k][i];
        const uint t = from + i/64*8 + i%8; if (t < c.rows) out[t*256 + g.x*8 + i%64/8] = v;
    }
}

// ---------------------------------------------------------------- shared expert
// Q8_0: 32 columns in 34 bytes, the factor and the codes. 8*RT rows from `start` on, tile after tile.
struct Codes { half4 low, high; };              // columns 4*fn to 4*fn + 7 of 32, as a lane needs them for matrices 0 to 3
inline Codes q8_codes(device const char * block, short fn) {
    device const ushort * q = (device const ushort *) (block + 2 + 4*fn);
    return {half4(as_type<char4>(ushort2(q[0], q[1]))), half4(as_type<char4>(ushort2(q[2], q[3])))};
}
// Gate and up (2048 -> 512) with SwiGLU, 16 outputs of both. Each SIMD group has 256 inputs.
template<short RT> kernel void experts_long_shared(constant Check & c [[buffer(0)]], device const char * gate [[buffer(1)]], device const char * up [[buffer(2)]], device const half4 * x [[buffer(3)]], device half * out [[buffer(4)]],
        constant uint & start [[buffer(30)]], uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8][2][RT*128]; const uint from = start + g.y*8*RT; const short fm = fm_of(lane), fn = fn_of(lane);
    device const half4 * in[RT][2]; FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) in[r][e] = x + (from + 8*r + fn + e)*512 + sg*64 + fm;
    const uint skip = (g.x*16 + fm)*2176 + sg*272; device const char * w[2] = {gate + skip, up + skip};
    float acc[2][2][RT][2] = {};
    for (short b = 0; b < 8; ++b) {
        simdgroup_half8x8 y[RT][4];
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) { const half4 v = in[r][e][8*b]; FOR_UNROLL (short s = 0; s < 4; ++s) y[r][s].thread_elements()[e] = v[s]; }
        FOR_UNROLL (short i = 0; i < 2; ++i) FOR_UNROLL (short t = 0; t < 2; ++t) {
            device const char * block = w[i] + t*(8*2176) + b*34; const Codes q = q8_codes(block, fn); const float scale = *(device const half *) block;
            simdgroup_float8x8 m[RT]; FOR_UNROLL (short r = 0; r < RT; ++r) m[r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short s = 0; s < 4; ++s) { simdgroup_half8x8 a; a.thread_elements()[0] = q.low[s]; a.thread_elements()[1] = q.high[s]; FOR_UNROLL (short r = 0; r < RT; ++r) simdgroup_multiply_accumulate(m[r], a, y[r][s], m[r]); }
            FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) acc[i][t][r][e] = fma(scale, m[r].thread_elements()[e], acc[i][t][r][e]);
        }
    }
    FOR_UNROLL (short i = 0; i < 2; ++i) FOR_UNROLL (short t = 0; t < 2; ++t) FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) part[sg][i][(r*2 + t)*64 + 2*lane + e] = acc[i][t][r][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = 2*sg + lane/16; n < 8*RT; n += 16) {
        const short o = lane%16; const uint place = ((n/8)*2 + o/8)*64 + 2*lane_of(o%8, n%8) + n%2;
        float2 v = 0; FOR_UNROLL (short s = 0; s < 8; ++s) v += float2(part[s][0][place], part[s][1][place]);
        if (from + n < c.rows) out[(from + n)*512 + g.x*16 + o] = half(clamp(silu(v.x)*v.y*(1/256.0f), -65504.0f, 65504.0f));
    }
}
// Down (512 -> 2048), 32 outputs. Each SIMD group has 64 inputs.
template<short RT> kernel void experts_long_shared_down(constant Check & c [[buffer(0)]], device const char * weights [[buffer(1)]], device const half4 * x [[buffer(2)]], device float * out [[buffer(3)]],
        constant uint & start [[buffer(30)]], uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8][RT*256]; const uint from = start + g.y*8*RT; const short fm = fm_of(lane), fn = fn_of(lane);
    device const char * w = weights + (g.x*32 + fm)*544 + sg*68;
    simdgroup_half8x8 y[2][RT][4]; float acc[4][RT][2];
    FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) FOR_UNROLL (short h = 0; h < 2; ++h) { const half4 v = x[(from + 8*r + fn + e)*128 + sg*16 + 8*h + fm]; FOR_UNROLL (short s = 0; s < 4; ++s) y[h][r][s].thread_elements()[e] = v[s]; }
    for (short t = 0; t < 4; ++t) {
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) acc[t][r][e] = 0;
        FOR_UNROLL (short h = 0; h < 2; ++h) {
            device const char * block = w + t*(8*544) + h*34; const Codes q = q8_codes(block, fn); const float scale = 256*float(*(device const half *) block);
            simdgroup_float8x8 m[RT]; FOR_UNROLL (short r = 0; r < RT; ++r) m[r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short s = 0; s < 4; ++s) { simdgroup_half8x8 a; a.thread_elements()[0] = q.low[s]; a.thread_elements()[1] = q.high[s]; FOR_UNROLL (short r = 0; r < RT; ++r) simdgroup_multiply_accumulate(m[r], a, y[h][r][s], m[r]); }
            FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) acc[t][r][e] = fma(scale, m[r].thread_elements()[e], acc[t][r][e]);
        }
    }
    FOR_UNROLL (short t = 0; t < 4; ++t) FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) part[sg][(r*4 + t)*64 + 2*lane + e] = acc[t][r][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = sg; n < 8*RT; n += 8) {
        if (from + n >= c.rows) return;
        const uint place = ((n/8)*4 + lane/8)*64 + 2*lane_of(lane%8, n%8) + n%2; float v = 0; FOR_UNROLL (short s = 0; s < 8; ++s) v += part[s][place];
        out[(from + n)*2048 + g.x*32 + lane] = v;
    }
}

// ---------------------------------------------------------------- experts
// The 16 values of IQ4_XS (from llama.cpp, MIT), divided by 128, for two codes at once: a byte holds both.
#define ROW(b) half2(-127,b)/128,half2(-104,b)/128,half2(-83,b)/128,half2(-65,b)/128,half2(-49,b)/128,half2(-35,b)/128,half2(-22,b)/128,half2(-10,b)/128,half2(1,b)/128,half2(13,b)/128,half2(25,b)/128,half2(38,b)/128,half2(53,b)/128,half2(69,b)/128,half2(89,b)/128,half2(113,b)/128
constant half2 iq4[256] = {ROW(-127),ROW(-104),ROW(-83),ROW(-65),ROW(-49),ROW(-35),ROW(-22),ROW(-10),ROW(1),ROW(13),ROW(25),ROW(38),ROW(53),ROW(69),ROW(89),ROW(113)};
#undef ROW

// Gate and up (IQ4_XS, 2048 -> 512) with SwiGLU, 8*T outputs of both for a tile. Each SIMD group has 256 inputs: a block of 136 bytes of each output, the factor, 8 scales of 6 bits, then 32 codes in 16
// bytes, columns 16 to 31 in the high halves. Also leaves the sum of every 8 values for down.
template<short RT, short T> kernel void experts_long_glu(device const char * gate [[buffer(1)]], device const char * up [[buffer(2)]], device const half4 * x [[buffer(3)]], device const Sorted & list [[buffer(4)]], device half * out [[buffer(5)]],
        device float * sums [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8][2][RT*T*64]; const Tile k = list.tile[RT - 1][g.y]; const short fm = fm_of(lane), fn = fn_of(lane);
    device const half4 * in[RT][2]; FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) in[r][e] = x + list.row[k.at + min(uint(8*r + fn + e), k.n - 1)]*512 + sg*64 + fm;
    const ulong skip = ulong(k.expert)*(512*1088) + (g.x*8*T + fm)*1088 + sg*136; device const uint2 * w[2] = {(device const uint2 *) (gate + skip), (device const uint2 *) (up + skip)};
    float acc[2][T][RT][2] = {};
    for (short b = 0; b < 8; ++b) {
        simdgroup_half8x8 y[RT][4];             // matrix s has inputs s, s + 4, ... s + 28 of the 32
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) { const half4 v = in[r][e][8*b]*(1/16.0h); FOR_UNROLL (short s = 0; s < 4; ++s) y[r][s].thread_elements()[e] = v[s]; }
        FOR_UNROLL (short i = 0; i < 2; ++i) FOR_UNROLL (short t = 0; t < T; ++t) {
            device const uint2 * block = w[i] + t*1088; const uint2 head = block[0], q = block[1 + 2*b + fn/2%2];
            const uchar4 code = as_type<uchar4>(fn >= 4 ? ((q.x >> 4) & 0x0f0f0f0fu) | (q.y & 0xf0f0f0f0u) : (q.x & 0x0f0f0f0fu) | ((q.y & 0x0f0f0f0fu) << 4));
            const float scale = float(as_type<half2>(head.x).x)*float(int(((head.y >> 4*b) & 15) | ((head.x >> (12 + 2*b)) & 48)) - 32);
            simdgroup_float8x8 m[RT]; FOR_UNROLL (short r = 0; r < RT; ++r) m[r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                const half2 v = iq4[code[s]]; simdgroup_half8x8 a; a.thread_elements()[0] = v.x; a.thread_elements()[1] = v.y;
                FOR_UNROLL (short r = 0; r < RT; ++r) simdgroup_multiply_accumulate(m[r], a, y[r][s], m[r]);
            }
            FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) acc[i][t][r][e] = fma(scale, m[r].thread_elements()[e], acc[i][t][r][e]);
        }
    }
    FOR_UNROLL (short i = 0; i < 2; ++i) FOR_UNROLL (short t = 0; t < T; ++t) FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) part[sg][i][(r*T + t)*64 + 2*lane + e] = acc[i][t][r][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short q = lane/8, o = lane%8, rows = 4/T;                 // a SIMD group: 4 times 8 values, of so many rows
    for (uint n = rows*sg + q/T; n < 8*RT; n += 8*rows) {
        const uint place = ((n/8)*T + q%T)*64 + 2*lane_of(o, n%8) + n%2;
        float2 v = 0; FOR_UNROLL (short s = 0; s < 8; ++s) v += float2(part[s][0][place], part[s][1][place]);
        v *= 128*16.0f; const half h = half(clamp(silu(v.x)*v.y*(1/256.0f), -272.0f, 272.0f));
        const float four = quad_sum(float(h)), eight = four + simd_shuffle_xor(four, 4);
        if (n >= k.n) continue;
        out[(k.at + n)*512 + (g.x*T + q%T)*8 + o] = h; if (!o) sums[(k.at + n)*64 + g.x*T + q%T] = eight;
    }
}

// Down (Q4_K, 512 -> 2048), 8*T outputs for a tile. Each SIMD group has 64 inputs: two times 32 codes, the second ones in the high halves of the same bytes. Of a block of 144 bytes for 256 inputs the first 16
// are two factors, then 8 scales and 8 smallest values of 6 bits.
template<short RT, short T> kernel void experts_long_down(device const char * weights [[buffer(1)]], device const half4 * x [[buffer(2)]], device const float * sums [[buffer(3)]], device const Sorted & list [[buffer(4)]], device half * out [[buffer(5)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8][RT*T*64]; const Tile k = list.tile[RT - 1][g.y]; const short fm = fm_of(lane), fn = fn_of(lane), four = sg%4;
    device const char * w = weights + ulong(k.expert)*(2048*288) + (g.x*8*T + fm)*288 + sg/4*144;
    simdgroup_half8x8 y[2][RT][4]; float of[2][RT][2], acc[T][RT][2];
    FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) {
        const uint s = k.at + min(uint(8*r + fn + e), k.n - 1); device const float4 * two = (device const float4 *) (sums + s*64) + 2*sg;
        FOR_UNROLL (short h = 0; h < 2; ++h) { const half4 v = x[s*128 + sg*16 + 8*h + fm]; FOR_UNROLL (short i = 0; i < 4; ++i) y[h][r][i].thread_elements()[e] = v[i]; of[h][r][e] = dot(two[h], float4(1)); }
    }
    for (short t = 0; t < T; ++t) {
        device const uchar * block = (device const uchar *) w + t*8*288; const float2 d = 256*float2(*(device const half2 *) block); const uint2 q = ((device const uint2 *) block)[2 + 4*four + fn/2];
        device const uchar * six = block + 4; FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) acc[t][r][e] = 0;
        FOR_UNROLL (short h = 0; h < 2; ++h) {
            const short j = 2*four + h; const uint scale = j < 4 ? six[j] & 63 : (six[j + 4] & 15) | ((six[j - 4] & 192) >> 2), least = j < 4 ? six[j + 4] & 63 : (six[j + 4] >> 4) | ((six[j] & 192) >> 2);
            const ushort4 a = (ushort4(as_type<uchar4>(q.x)) >> (4*h)) & 15, b = (ushort4(as_type<uchar4>(q.y)) >> (4*h)) & 15;
            const half4 low = as_type<half4>(a | 0x6400) - 1032.0h, high = as_type<half4>(b | 0x6400) - 1032.0h;      // the code becomes the fraction of an FP16 number from 1024 on; then -8 to 7
            simdgroup_float8x8 m[RT]; FOR_UNROLL (short r = 0; r < RT; ++r) m[r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short s = 0; s < 4; ++s) { simdgroup_half8x8 v; v.thread_elements()[0] = low[s]; v.thread_elements()[1] = high[s]; FOR_UNROLL (short r = 0; r < RT; ++r) simdgroup_multiply_accumulate(m[r], v, y[h][r][s], m[r]); }
            const float by = d.x*float(scale), under = 8*by - d.y*float(least);
            FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) acc[t][r][e] += fma(by, m[r].thread_elements()[e], under*of[h][r][e]);
        }
    }
    FOR_UNROLL (short t = 0; t < T; ++t) FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) part[sg][(r*T + t)*64 + 2*lane + e] = acc[t][r][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short q = lane/8, o = lane%8, rows = 4/T;
    for (uint n = rows*sg + q/T; n < 8*RT; n += 8*rows) {
        const uint place = ((n/8)*T + q%T)*64 + 2*lane_of(o, n%8) + n%2; float v = 0; FOR_UNROLL (short s = 0; s < 8; ++s) v += part[s][place];
        if (n < k.n) out[(k.at + n)*2048 + (g.x*T + q%T)*8 + o] = half(clamp(v, -65504.0f, 65504.0f));
    }
}
// One or two rows, without matrices, as in experts.metal: a SIMD group shares the inputs of 4 outputs (gate and up) or 8 (down).
struct Values { half4 low, high; };             // of the low halves of four bytes, then of the high halves
inline Values iq4_take(uint bytes) {
    const ushort2 even = as_type<ushort2>(bytes & 0x00ff00ffu), odd = as_type<ushort2>((bytes >> 8) & 0x00ff00ffu); const half2 a = iq4[even.x], b = iq4[odd.x], c = iq4[even.y], d = iq4[odd.y];
    return {half4(a.x, b.x, c.x, d.x), half4(a.y, b.y, c.y, d.y)};
}
template<short M> inline void few_glu(device const uint2 * gate, device const uint2 * up, device const half4 * x, device half * out, device const Sorted & list, uint first, uint row, ushort lane) {
    const short j = (lane%16)/2, side = lane%2; const ushort low = 4*j, high = 12 + 2*j;
    float2 sum[4*M]; FOR_UNROLL (short i = 0; i < 4*M; ++i) sum[i] = 0;
    uint from[M]; FOR_UNROLL (short m = 0; m < M; ++m) from[m] = list.row[first + m]*512 + (lane/16)*64 + j*8 + side*2;
    uint block = (row*8 + lane/16)*17;          // of 256 columns: 17 pairs of 32 bits, the factor and the scales, then two pairs for every 32 columns
    for (short b = 0; b < 4; ++b) {
        half4 y[M][4]; FOR_UNROLL (short m = 0; m < M; ++m) { FOR_UNROLL (short i = 0; i < 4; ++i) y[m][i] = x[from[m] + i%2 + i/2*4]*(1/16.0h); from[m] += 128; }
        _Pragma("clang loop unroll(disable)") for (short r = 0; r < 4; ++r) {
            const uint begin = block + r*136; float2 scale, part[M];
            FOR_UNROLL (short g = 0; g < 2; ++g) {
                device const uint2 * w = g ? up : gate; const uint2 head = w[begin], code = w[begin + 1 + 2*j + side];
                scale[g] = float(as_type<half2>(head.x).x)*float(int(((head.y >> low) & 15) | ((head.x >> high) & 48)) - 32);
                const Values a = iq4_take(code.x), c = iq4_take(code.y);
                FOR_UNROLL (short m = 0; m < M; ++m) part[m][g] = float(dot(a.low, y[m][0])) + float(dot(c.low, y[m][1])) + float(dot(a.high, y[m][2])) + float(dot(c.high, y[m][3]));
            }
            FOR_UNROLL (short m = 0; m < M; ++m) sum[r*M + m] = fma(scale, part[m], sum[r*M + m]);
        }
        block += 34;
    }
    float2 v = 0; FOR_UNROLL (short i = 0; i < 4*M; ++i) { const float2 whole = simd_sum(sum[i]); v = select(v, whole, bool2(lane == i)); }
    v *= 128*16.0f;
    if (lane < 4*M) out[(first + lane%M)*512 + row + lane/M] = half(clamp(silu(v.x)*v.y*(1/256.0f), -272.0f, 272.0f));
}
kernel void experts_long_glu_2(device const char * gate [[buffer(1)]], device const char * up [[buffer(2)]], device const half4 * x [[buffer(3)]], device const Sorted & list [[buffer(4)]], device half * out [[buffer(5)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const Tile k = list.tile[4][g.y]; const ulong skip = ulong(k.expert)*(512*1088); device const uint2 * a = (device const uint2 *) (gate + skip), * b = (device const uint2 *) (up + skip); const uint row = g.x*32 + sg*4;
    if (k.n == 1) few_glu<1>(a, b, x, out, list, k.at, row, lane); else few_glu<2>(a, b, x, out, list, k.at, row, lane);
}
template<short M> inline void few_down(device const uint4 * w, device const half4 * x, device half * out, uint slot, uint row, ushort lane) {
    const short l = lane%16, part = l/2, side = l%2, part4 = part%4, upper = lane/16*4; const ushort shift = 16*(part4%2); const bool high = part4 > 1;
    half4 y[M][8]; float2 total[M];
    FOR_UNROLL (short m = 0; m < M; ++m) {
        const uint from = (slot + m)*128 + part*16 + side*4; float4 a = 0, b = 0;
        FOR_UNROLL (short i = 0; i < 4; ++i) { y[m][i] = x[from + i]; y[m][4 + i] = x[from + 8 + i]; a += float4(y[m][i]); b += float4(y[m][4 + i]); }
        total[m] = float2(dot(a, float4(1)), dot(b, float4(1)));
    }
    float sum[4*M]; const uint first = ((row + upper)*2 + part/4)*9;
    _Pragma("clang loop unroll(disable)") for (short r = 0; r < 4; ++r) {
        const uint4 head = w[first + r*18], code = w[first + r*18 + 1 + 2*part4 + side]; half2 s[M]; FOR_UNROLL (short m = 0; m < M; ++m) s[m] = 0;
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            const uint2 c = uint2(code[i], code[i] >> 8);
            const half4 a = as_type<half4>((c & 0x000f000fu) | 0x64006400u) - 1032, b = (as_type<half4>((c & 0x00f000f0u) | 0x64006400u) - 1152)/16; const half4 v = a.xzyw, u = b.xzyw;
            FOR_UNROLL (short m = 0; m < M; ++m) { s[m].x += dot(v, y[m][i]); s[m].y += dot(u, y[m][4 + i]); }
        }
        const uint3 t = head.yzw >> shift; const uint scales = high ? (t.z & 0x0f0fu) | ((t.x >> 2) & 0x3030u) : t.x & 0x3f3fu, least = high ? ((t.z >> 4) & 0x0f0fu) | ((t.y >> 2) & 0x3030u) : t.y & 0x3f3fu;
        const float2 d = 256*float2(as_type<half2>(head.x)), by = d.x*float2(as_type<uchar4>(scales).xy), under = d.y*float2(as_type<uchar4>(least).xy) - 8*by;
        FOR_UNROLL (short m = 0; m < M; ++m) sum[r*M + m] = dot(by, float2(s[m])) - dot(under, total[m]);
    }
    FOR_UNROLL (short i = 0; i < 4*M; ++i) { float v = sum[i]; FOR_UNROLL (short k = 1; k < 16; k *= 2) v += simd_shuffle_xor(v, ushort(k)); if (l == i) out[(slot + i%M)*2048 + row + upper + i/M] = half(clamp(v, -65504.0f, 65504.0f)); }
}
kernel void experts_long_down_2(device const char * weights [[buffer(1)]], device const half4 * x [[buffer(2)]], device const float * sums [[buffer(3)]], device const Sorted & list [[buffer(4)]], device half * out [[buffer(5)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const Tile k = list.tile[4][g.y]; device const uint4 * w = (device const uint4 *) (weights + ulong(k.expert)*(2048*288)); const uint row = g.x*64 + sg*8;
    if (k.n == 1) few_down<1>(w, x, out, k.at, row, lane); else few_down<2>(w, x, out, k.at, row, lane);
}
#define SIZES(NAME) template [[host_name(#NAME "_8")]] kernel decltype(NAME<1>) NAME<1>; template [[host_name(#NAME "_16")]] kernel decltype(NAME<2>) NAME<2>; \
    template [[host_name(#NAME "_24")]] kernel decltype(NAME<3>) NAME<3>; template [[host_name(#NAME "_32")]] kernel decltype(NAME<4>) NAME<4>;
SIZES(experts_long_router)
SIZES(experts_long_shared)
SIZES(experts_long_shared_down)
// The same for the experts' products, with 8*T outputs
#define WIDTHS(HOST, NAME, T) template [[host_name(HOST "_8")]] kernel decltype(NAME<1, T>) NAME<1, T>; template [[host_name(HOST "_16")]] kernel decltype(NAME<2, T>) NAME<2, T>; \
    template [[host_name(HOST "_24")]] kernel decltype(NAME<3, T>) NAME<3, T>; template [[host_name(HOST "_32")]] kernel decltype(NAME<4, T>) NAME<4, T>;
WIDTHS("experts_long_glu16", experts_long_glu, 2)
WIDTHS("experts_long_glu8", experts_long_glu, 1)
WIDTHS("experts_long_down32", experts_long_down, 4)
WIDTHS("experts_long_down16", experts_long_down, 2)
WIDTHS("experts_long_down8", experts_long_down, 1)

// A row's 8 experts by their shares, and the shared expert by its gate. Groups: 2 x rows, a thread has 4 of the 2,048 outputs.
kernel void experts_long_sum(constant Check & c [[buffer(0)]], device const half4 * x [[buffer(1)]], device const Sorted & list [[buffer(2)]], device const float * share [[buffer(3)]], device const float4 * shared [[buffer(4)]],
        device const float * gate [[buffer(5)]], device float4 * out [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]]) {
    const uint t = g.y, o = g.x*256 + id; if (t >= c.rows) return;
    float4 v = shared[t*512 + o]/(1.0f + exp(-gate[t]));
    FOR_UNROLL (short k = 0; k < 8; ++k) v = fma(float4(x[list.slot[t*8 + k]*512 + o]), share[t*8 + k], v);
    out[t*512 + o] = v;
}
