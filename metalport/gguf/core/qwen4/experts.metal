// Qwen4's experts, fast only: router and choice, the shared expert, then the chosen experts in 2 steps. What they calculate is in qwen4_plain.metal, the steps are in experts.mm.
//
// The chip makes the list of the work itself. Rows of text with the same expert share a pass in pairs, so that its weights are unpacked once for two.
//
// Measured on an M4 Max, us for a layer, both products together at 4 / 8 rows: 126 / 197. Only reading the same weights: 116 / 176, calculating with weights from the cache: 110 / 190.
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
// Rows that a set takes. 9 to 16 rows are two sets side by side, and the second one may calculate rows that nobody asked for.
constant int W = rows < 8 ? rows : 8;

// A lane of an 8 x 8 matrix holds row `lane_row` and the columns `lane_col` and `lane_col` + 1.
inline short lane_row(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short lane_col(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }
inline float lanes_of_row(float v) { v += simd_shuffle_xor(v, 1); return v + simd_shuffle_xor(v, 8); }        // over the 4 lanes with the same lane_row

// ---------------------------------------------------------------- products with Q8_0
// One thread group takes 16 outputs, each of its 8 SIMD groups an eighth of the inputs. 2 to 8 rows of text: 8 x 8 matrices. One row: a lane has 8 inputs of every 32.
struct Product { uint in, out, from, to; };      // number of inputs and outputs, values from one row of text to the next
inline void q8_codes(device const ushort * q, thread half2 * f) {        // 8 codes: columns 0 and 2, 1 and 3, 4 and 6, 5 and 7
    FOR_UNROLL (short a = 0; a < 2; ++a) {
        const ushort2 w = ushort2(q[2*a], q[2*a + 1]) ^ 0x8080;
        f[2*a] = as_type<half2>(ushort2((w & 0x00FF) | 0x6400)) - 1152.0h; f[2*a + 1] = as_type<half2>(ushort2((w >> 8) | 0x6400)) - 1152.0h;
    }
}
template<typename V> inline V silu(V v) { return v/(1.0f + exp(-v)); }
// GLU: the input is silu(gate)*up, and both lie in x, up behind all rows of gate.
template<bool GLU, typename V> inline V q8_input(device const float * x, uint at, uint up) {
    const V v = *(device const V *) (x + at); if (!GLU) return v;
    return silu(v)*(*(device const V *) (x + at + up));
}
template<bool GLU> inline void q8_product(device const char * w, device const float * x, device float * out, constant Product & a, threadgroup float * part, uint g, ushort lane, ushort sg) {
    const short fm = lane_row(lane), fn = lane_col(lane), blocks = a.in/256; const uint row = g*16, pitch = a.in/32*34, first = sg*blocks, up = 8*a.from;
    if (W == 1) {
        float acc[2] = {0, 0}; const uint at = first*32 + 4*fn;
        for (short b = 0; b < blocks; ++b) {
            const float4 v0 = q8_input<GLU, float4>(x, at + b*32, up), v1 = q8_input<GLU, float4>(x, at + b*32 + 4, up);
            FOR_UNROLL (short t = 0; t < 2; ++t) {
                device const char * block = w + (row + 8*t + fm)*pitch + (first + b)*34; half2 f[4]; q8_codes((device const ushort *) (block + 2 + 4*fn), f);
                acc[t] += float(*(device const half *) block)*(dot(float4(half4(f[0], f[1])), v0.xzyw) + dot(float4(half4(f[2], f[3])), v1.xzyw));
            }
        }
        FOR_UNROLL (short t = 0; t < 2; ++t) { const float v = lanes_of_row(acc[t]); if (!fn) part[(sg*2 + t)*8 + fm] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg || lane >= 16) return;
        float all = 0; FOR_UNROLL (short s = 0; s < 8; ++s) all += part[s*16 + lane];
        out[row + lane] = all; return;
    }
    float acc[2][2] = {{0, 0}, {0, 0}}; uint at[2]; FOR_UNROLL (short e = 0; e < 2; ++e) at[e] = min(fn + e, W - 1)*a.from + first*32 + 8*(fm/2) + 2*(fm%2);
    for (short b = 0; b < blocks; ++b) {
        float2 v[2][2]; FOR_UNROLL (short e = 0; e < 2; ++e) FOR_UNROLL (short i = 0; i < 2; ++i) v[e][i] = q8_input<GLU, float2>(x, at[e] + b*32 + 4*i, up);
        FOR_UNROLL (short t = 0; t < 2; ++t) {
            device const char * block = w + (row + 8*t + fm)*pitch + (first + b)*34; half2 f[4]; q8_codes((device const ushort *) (block + 2 + 4*fn), f);
            simdgroup_float8x8 m = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_half8x8 ma; ma.thread_elements()[0] = f[s].x; ma.thread_elements()[1] = f[s].y;
                simdgroup_float8x8 mb; mb.thread_elements()[0] = v[0][s/2][s%2]; mb.thread_elements()[1] = v[1][s/2][s%2];
                simdgroup_multiply_accumulate(m, ma, mb, m);
            }
            const float d = *(device const half *) block; FOR_UNROLL (short e = 0; e < 2; ++e) acc[t][e] = fma(d, m.thread_elements()[e], acc[t][e]);
        }
    }
    FOR_UNROLL (short t = 0; t < 2; ++t) FOR_UNROLL (short e = 0; e < 2; ++e) part[(sg*2 + t)*64 + 2*lane + e] = acc[t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short i = sg*32 + lane; if (i >= 128) return;
    float all = 0; FOR_UNROLL (short s = 0; s < 8; ++s) all += part[s*128 + i];
    const short l = (i % 64)/2, t = lane_col(l) + i%2; if (t < W) out[t*a.to + row + i/64*8 + lane_row(l)] = all;
}
#define Q8(NAME, GLU) kernel void NAME(device const char * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]], constant Product & a [[buffer(30)]], \
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { threadgroup float part[1024]; q8_product<GLU>(w, x, out, a, part, g, lane, sg); }
Q8(experts_q8, false)
Q8(experts_q8_glu, true)

// ---------------------------------------------------------------- router, choice and the list of work
// Router (FP32, 2048 -> 256) and the shared expert's gate, a single output with its own weights. For up to 4 rows: a SIMD group has one output. 4 outputs for each load of the inputs weren't faster.
kernel void experts_router_few(device const float4 * w [[buffer(1)]], device const float4 * shared [[buffer(2)]], device const float4 * x [[buffer(3)]], device float * out [[buffer(4)]], device float * gate [[buffer(5)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint o = g*4 + sg; if (o > 256) return;
    device const float4 * v = (o == 256 ? shared : w + o*512) + lane; float sum[4]; FOR_UNROLL (short t = 0; t < 4; ++t) sum[t] = 0;
    for (short i = 0; i < 16; i += 4) {
        float4 a[4]; FOR_UNROLL (short k = 0; k < 4; ++k) a[k] = v[(i + k)*32];
        FOR_UNROLL (short t = 0; t < 4; ++t) if (t < W) FOR_UNROLL (short k = 0; k < 4; ++k) sum[t] += dot(a[k], x[t*512 + (i + k)*32 + lane]);
    }
    FOR_UNROLL (short t = 0; t < 4; ++t) if (t < W) { const float s = simd_sum(sum[t]); if (!lane) { if (o == 256) gate[t] = s; else out[t*256 + o] = s; } }
}
// The same in 8x8 tiles, better from 5 rows on. A thread group has 8 outputs, each of its 8 SIMD groups an eighth of the inputs. The last group has the shared gate.
kernel void experts_router_tiles(device const float * w [[buffer(1)]], device const float * shared [[buffer(2)]], device const float * x [[buffer(3)]], device float * out [[buffer(4)]], device float * gate [[buffer(5)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8][64]; x += sg*256;
    if (g == 32) {
        shared += sg*256 + 4*lane;
        for (short t = 0; t < W; ++t) {
            device const float * y = x + t*2048 + 4*lane;
            const float s = simd_sum(dot(*(device const float4 *) shared, *(device const float4 *) y) + dot(*(device const float4 *) (shared + 128), *(device const float4 *) (y + 128))); if (!lane) part[sg][t] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg || lane >= W) return;
        float s = 0; FOR_UNROLL (short k = 0; k < 8; ++k) s += part[k][lane];
        gate[lane] = s; return;
    }
    w += g*8*2048 + sg*256; simdgroup_float8x8 m = make_filled_simdgroup_matrix<float, 8>(0.0f);
    FOR_UNROLL (short i = 0; i < 256; i += 8) { simdgroup_float8x8 a, b; simdgroup_load(a, w + i, 2048); simdgroup_load(b, x + i, 2048, 0, true); simdgroup_multiply_accumulate(m, a, b, m); }
    simdgroup_store(m, part[sg], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short i = sg*32 + lane; if (i >= 64) return;
    float s = 0; FOR_UNROLL (short k = 0; k < 8; ++k) s += part[k][i];
    if (i%8 < W) out[(i%8)*256 + g*8 + i/8] = s;
}

// A pass: an expert, and one or two places that use it. A place is one of the 8 experts of a row of text. Experts with more users have several passes.
struct Pass { uint expert, n, at[2]; };
struct List { uint count, unused[3]; Pass pass[64]; };

// One thread group, a SIMD group for each row of text. First the 8 best of 256, best first, and their shares: softmax over all, then divided by the sum of the chosen ones, is the same as softmax over the
// chosen ones. Then the list of passes, a thread for each place.
// Only rows that count get into the list: a round is encoded for as many rows as a chat can have, and each chat's Check says how many there are. The others get a share of -1 and cost nothing further on.
struct Asked { uint from, rows, chats; };      // the set's first row, its rows, and the chats of the whole check
inline bool counts(device const Check * checks, constant Asked & a, uint t) {
    if (t >= a.rows) return false;
    bool some = false; for (uint i = 1; i <= a.chats; ++i) some = some || (a.from + t >= checks[i].row && a.from + t < checks[i].row + checks[i].rows);
    return some;
}
kernel void experts_choice(device const float * logits [[buffer(1)]], device List & list [[buffer(2)]], device float * share [[buffer(3)]], device const Check * checks [[buffer(4)]], device uint * chosen [[buffer(5)]], constant Asked & a [[buffer(30)]],
        ushort lane [[thread_index_in_simdgroup]], ushort t [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint ids[64]; threadgroup atomic_uint users[256][2], starts[2];      // bit masks of places: who uses an expert, and where passes begin
    if (!counts(checks, a, t)) { if (lane < 8 && t < 8) share[t*8 + lane] = -1; }
    else {
        float v[8], best[8]; FOR_UNROLL (short i = 0; i < 8; ++i) v[i] = logits[t*256 + i*32 + lane];
        FOR_UNROLL (short k = 0; k < 8; ++k) {
            float top = v[0]; short at = 0; FOR_UNROLL (short i = 1; i < 8; ++i) if (v[i] > top) { top = v[i]; at = i; }
            best[k] = simd_max(top); const ushort owner = simd_min(top == best[k] ? lane : ushort(32));
            if (lane == owner) { ids[t*8 + k] = at*32 + lane; v[at] = -INFINITY; } else if (owner == 32 && !lane) ids[t*8 + k] = k;      // 32: nothing but NaN. Then any valid number will do
        }
        float sum = 0; FOR_UNROLL (short k = 0; k < 8; ++k) sum += exp(best[k] - best[0]);
        if (lane < 8) share[t*8 + lane] = exp(best[lane] - best[0])/sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint p = t*32 + lane; const bool mine = p < 64 && counts(checks, a, p/8); const uint e = mine ? ids[p] : 0; if (mine) chosen[p] = e; if (p == 0) FOR_UNROLL (short i = 0; i < 2; ++i) atomic_store_explicit(&starts[i], 0, memory_order_relaxed);
    if (mine) FOR_UNROLL (short i = 0; i < 2; ++i) atomic_store_explicit(&users[e][i], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mine) atomic_fetch_or_explicit(&users[e][p/32], 1u << p%32, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 below = p < 32 ? uint2((1u << p) - 1, 0) : uint2(~0u, (1u << p%32) - 1); uint2 after = 0; bool start = false;      // a place begins a pass if an even number of its expert's users lies before it
    if (mine) {
        const uint2 all = uint2(atomic_load_explicit(&users[e][0], memory_order_relaxed), atomic_load_explicit(&users[e][1], memory_order_relaxed)), before = all & below;
        after = all & ~below; after[p/32] &= ~(1u << p%32);
        start = (popcount(before.x) + popcount(before.y))%2 == 0; if (start) atomic_fetch_or_explicit(&starts[p/32], 1u << p%32, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 all = uint2(atomic_load_explicit(&starts[0], memory_order_relaxed), atomic_load_explicit(&starts[1], memory_order_relaxed)), before = all & below;
    if (p == 0) list.count = popcount(all.x) + popcount(all.y);
    if (start) { const bool two = after.x || after.y; list.pass[popcount(before.x) + popcount(before.y)] = Pass{e, two ? 2u : 1u, {p, !two ? p : after.x ? ctz(after.x) : 32 + ctz(after.y)}}; }
}

// ---------------------------------------------------------------- experts
// The 16 values of IQ4_XS (from llama.cpp, MIT) for two columns at once: a byte holds the codes of both.
#define ROW(b) half2(-127,b)/128,half2(-104,b)/128,half2(-83,b)/128,half2(-65,b)/128,half2(-49,b)/128,half2(-35,b)/128,half2(-22,b)/128,half2(-10,b)/128,half2(1,b)/128,half2(13,b)/128,half2(25,b)/128,half2(38,b)/128,half2(53,b)/128,half2(69,b)/128,half2(89,b)/128,half2(113,b)/128
constant half2 iq4[256] = {ROW(-127),ROW(-104),ROW(-83),ROW(-65),ROW(-49),ROW(-35),ROW(-22),ROW(-10),ROW(1),ROW(13),ROW(25),ROW(38),ROW(53),ROW(69),ROW(89),ROW(113)};
#undef ROW
struct Values { half4 low, high; };     // of the low halves of four bytes, then of the high halves
inline Values iq4_take(uint bytes) {
    const ushort2 even = as_type<ushort2>(bytes & 0x00ff00ffu), odd = as_type<ushort2>((bytes >> 8) & 0x00ff00ffu); const half2 a = iq4[even.x], b = iq4[odd.x], c = iq4[even.y], d = iq4[odd.y];
    return {half4(a.x, b.x, c.x, d.x), half4(a.y, b.y, c.y, d.y)};
}
#define WEIGHT_ROWS _Pragma("clang loop unroll(disable)") for (short r = 0; r < 4; ++r)      // unrolled, it is slower

// Gate and up (IQ4_XS, 2048 -> 512) with SwiGLU: 4 outputs of both for M rows of text. 8 outputs for each load of the inputs were slower. A lane has 16 columns of every 512.
// T: half or float, for the inputs, the products and the values that go to the next step; sums are FP32 in both. FP16 ends at 65504: inputs are divided by 16, the results by 256. Largest result seen:
// 49,740 (JSON).
template<typename T, short M> inline void glu(device const uint2 * gate, device const uint2 * up, device const vec<T, 4> * x, device T * out, thread const uint * at, uint row, ushort lane) {
    const short j = (lane%16)/2, side = lane%2; const ushort low = 4*j, high = 12 + 2*j;
    float2 sum[4*M]; FOR_UNROLL (short i = 0; i < 4*M; ++i) sum[i] = 0;
    uint from[M]; FOR_UNROLL (short m = 0; m < M; ++m) from[m] = (at[m]/8)*512 + (lane/16)*64 + j*8 + side*2;
    uint block = (row*8 + lane/16)*17;      // of 256 columns: 17 pairs of 32 bits, the factor and the scales, then two pairs for every 32 columns
    for (short b = 0; b < 4; ++b) {
        vec<T, 4> y[M][4]; FOR_UNROLL (short m = 0; m < M; ++m) { FOR_UNROLL (short i = 0; i < 4; ++i) y[m][i] = x[from[m] + i%2 + i/2*4]*T(1/16.0h); from[m] += 128; }
        WEIGHT_ROWS {
            const uint first = block + r*136; float2 scale, part[M];
            FOR_UNROLL (short g = 0; g < 2; ++g) {
                device const uint2 * w = g ? up : gate; const uint2 head = w[first], code = w[first + 1 + 2*j + side];
                scale[g] = float(as_type<half2>(head.x).x)*float(short(((head.y >> low) & 15) | ((head.x >> high) & 48)) - 32);
                const Values a = iq4_take(code.x), c = iq4_take(code.y); const vec<T, 4> v[4] = {vec<T, 4>(a.low), vec<T, 4>(c.low), vec<T, 4>(a.high), vec<T, 4>(c.high)};
                FOR_UNROLL (short m = 0; m < M; ++m) part[m][g] = float(dot(v[0], y[m][0])) + float(dot(v[1], y[m][1])) + float(dot(v[2], y[m][2])) + float(dot(v[3], y[m][3]));
            }
            FOR_UNROLL (short m = 0; m < M; ++m) sum[r*M + m] = fma(scale, part[m], sum[r*M + m]);
        }
        block += 34;
    }
    float2 v = 0; FOR_UNROLL (short i = 0; i < 4*M; ++i) { const float2 whole = simd_sum(sum[i]); v = select(v, whole, lane == i); }
    v *= 128*16.0f;
    if (lane >= 4*M) return;
    const float y = silu(v.x)*v.y*(1/256.0f); out[at[lane%M]*512 + row + lane/M] = sizeof(T) == 4 ? T(y) : T(clamp(y, -272.0f, 272.0f));      // 16 times this times a code of 15 still fits
}
// Groups: 128 x places. Groups behind the end of the list have nothing to do. Giving a group two passes instead was slower (M4 Max, 2 rows: 55 us against 48).
template<typename T> kernel void experts_glu(device const char * gate [[buffer(1)]], device const char * up [[buffer(2)]], device const vec<T, 4> * x [[buffer(3)]], device const List & list [[buffer(4)]], device T * out [[buffer(5)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (g.y >= list.count) return;
    const Pass m = list.pass[g.y]; const ulong skip = ulong(m.expert)*(512*1088); device const uint2 * a = (device const uint2 *) (gate + skip), * b = (device const uint2 *) (up + skip);
    if (m.n == 1) glu<T, 1>(a, b, x, out, m.at, g.x*4, lane); else glu<T, 2>(a, b, x, out, m.at, g.x*4, lane);
}
typedef decltype(experts_glu<half>) glu_half; typedef decltype(experts_glu<float>) glu_full;
template [[host_name("experts_glu_half")]] kernel glu_half experts_glu<half>;
template [[host_name("experts_glu_full")]] kernel glu_full experts_glu<float>;

// Down (Q4_K, 512 -> 2048), 8 outputs for M rows of text: 16 lanes share 4 outputs, each has 32 columns. A block of 256 columns is 9 times 128 bits: factors and scales, then the codes.
template<typename T, short M> inline void down(device const uint4 * w, device const vec<T, 4> * x, threadgroup float * out, thread const uint * at, uint row, ushort lane) {
    const short l = lane%16, part = l/2, side = l%2, part4 = part%4, upper = lane/16*4; const ushort shift = 16*(part4%2); const bool high = part4 > 1;
    vec<T, 4> y[M][8]; float2 total[M];
    FOR_UNROLL (short m = 0; m < M; ++m) {
        const uint from = at[m]*128 + part*16 + side*4; float4 a = 0, b = 0;
        FOR_UNROLL (short i = 0; i < 4; ++i) { y[m][i] = x[from + i]; y[m][4 + i] = x[from + 8 + i]; a += float4(y[m][i]); b += float4(y[m][4 + i]); }
        total[m] = float2(dot(a, float4(1)), dot(b, float4(1)));
    }
    float sum[4*M]; const uint first = ((row + upper)*2 + part/4)*9;
    WEIGHT_ROWS {
        const uint4 head = w[first + r*18], code = w[first + r*18 + 1 + 2*part4 + side]; vec<T, 2> s[M]; FOR_UNROLL (short m = 0; m < M; ++m) s[m] = 0;
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            const uint2 c = uint2(code[i], code[i] >> 8);           // the code becomes the fraction of an FP16 number from 1024 on; then -8 to 7
            const half4 a = as_type<half4>((c & 0x000f000fu) | 0x64006400u) - 1032, b = (as_type<half4>((c & 0x00f000f0u) | 0x64006400u) - 1152)/16;
            const vec<T, 4> v = vec<T, 4>(a.xzyw), u = vec<T, 4>(b.xzyw);
            FOR_UNROLL (short m = 0; m < M; ++m) { s[m].x += dot(v, y[m][i]); s[m].y += dot(u, y[m][4 + i]); }
        }
        const uint3 t = head.yzw >> shift;              // six bits each: the scale and the smallest value of both groups of 32 columns
        const uint scales = high ? (t.z & 0x0f0fu) | ((t.x >> 2) & 0x3030u) : t.x & 0x3f3fu, least = high ? ((t.z >> 4) & 0x0f0fu) | ((t.y >> 2) & 0x3030u) : t.y & 0x3f3fu;
        const float2 d = 256*float2(as_type<half2>(head.x)), by = d.x*float2(as_type<uchar4>(scales).xy), under = d.y*float2(as_type<uchar4>(least).xy) - 8*by;
        FOR_UNROLL (short m = 0; m < M; ++m) sum[r*M + m] = dot(by, float2(s[m])) - dot(under, total[m]);
    }
    FOR_UNROLL (short i = 0; i < 4*M; ++i) { float v = sum[i]; FOR_UNROLL (short k = 1; k < 16; k *= 2) v += simd_shuffle_xor(v, ushort(k)); if (l == i) out[at[i%M]*8 + upper + i/M] = v; }
}
// A thread group has 8 outputs of all chosen experts, a SIMD group one pass after the other. So their weighted sum needs no step of its own, and the shared expert is added on the way.
template<typename T> kernel void experts_down(device const char * weights [[buffer(1)]], device const vec<T, 4> * x [[buffer(2)]], device const List & list [[buffer(3)]], device const float * by [[buffer(4)]],
        device const float * shared [[buffer(5)]], device const float * gate [[buffer(6)]], device float * out [[buffer(7)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort simds [[simdgroups_per_threadgroup]]) {
    threadgroup float part[64*8];
    for (uint i = sg; i < list.count; i += simds) {
        const Pass m = list.pass[i]; device const uint4 * w = (device const uint4 *) (weights + ulong(m.expert)*(2048*288));
        if (m.n == 1) down<T, 1>(w, x, part, m.at, g*8, lane); else down<T, 2>(w, x, part, m.at, g*8, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int i = sg*32 + lane, t = i/8, o = i%8; if (t >= W) return;
    float sum = 0; if (by[t*8] >= 0) FOR_UNROLL (short k = 0; k < 8; ++k) sum += by[t*8 + k]*part[(t*8 + k)*8 + o];      // less than 0: a row that does not count
    out[t*2048 + g*8 + o] = sum + shared[t*2048 + g*8 + o]/(1.0f + exp(-gate[t]));
}
typedef decltype(experts_down<half>) down_half; typedef decltype(experts_down<float>) down_full;
template [[host_name("experts_down_half")]] kernel down_half experts_down<half>;
template [[host_name("experts_down_full")]] kernel down_full experts_down<float>;
#undef WEIGHT_ROWS
