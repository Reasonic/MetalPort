// Qwen4's experts for 1 to 8 rows, fast only: router and choice, the shared expert, then the chosen experts in 2 steps. What they calculate is in qwen4_plain.metal, the steps are in experts.mm.
//
// The chip makes the list of the work itself. Rows of text with the same expert share a pass in pairs, so that its weights are unpacked once for two.
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

// A lane of an 8 x 8 matrix holds row `lane_row` and the columns `lane_col` and `lane_col` + 1.
inline short lane_row(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short lane_col(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }
inline float lanes_of_row(float v) { v += simd_shuffle_xor(v, 1); return v + simd_shuffle_xor(v, 8); }        // over the 4 lanes with the same lane_row

// ---------------------------------------------------------------- products with Q8_0
// One thread group takes 16 outputs, each of its 8 SIMD groups an eighth of the inputs. 2 to 8 rows of text: 8 x 8 matrices. One row: a lane has 8 inputs of every 32, FP16 products.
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
    const short fm = lane_row(lane), fn = lane_col(lane), blocks = a.in/256; const uint row = g*16, pitch = a.in/32*34, first = sg*blocks, up = 16*a.from;
    if (rows == 1) {
        float acc[2] = {0, 0}; const uint at = first*32 + 4*fn;
        for (short b = 0; b < blocks; ++b) {
            const half4 v0 = half4(q8_input<GLU, float4>(x, at + b*32, up)), v1 = half4(q8_input<GLU, float4>(x, at + b*32 + 4, up));
            FOR_UNROLL (short t = 0; t < 2; ++t) {
                device const char * block = w + (row + 8*t + fm)*pitch + (first + b)*34; half2 f[4]; q8_codes((device const ushort *) (block + 2 + 4*fn), f);
                acc[t] += float(*(device const half *) block)*(float(dot(half4(f[0], f[1]), v0.xzyw)) + float(dot(half4(f[2], f[3]), v1.xzyw)));
            }
        }
        FOR_UNROLL (short t = 0; t < 2; ++t) { const float v = lanes_of_row(acc[t]); if (!fn) part[(sg*2 + t)*8 + fm] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg || lane >= 16) return;
        float all = 0; FOR_UNROLL (short s = 0; s < 8; ++s) all += part[s*16 + lane];
        out[row + lane] = all; return;
    }
    float acc[2][2] = {{0, 0}, {0, 0}}; uint at[2]; FOR_UNROLL (short e = 0; e < 2; ++e) at[e] = min(fn + e, rows - 1)*a.from + first*32 + 8*(fm/2) + 2*(fm%2);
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
    const short l = (i % 64)/2, t = lane_col(l) + i%2; if (t < rows) out[t*a.to + row + i/64*8 + lane_row(l)] = all;
}
#define Q8(NAME, GLU) kernel void NAME(device const char * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]], constant Product & a [[buffer(30)]], \
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { threadgroup float part[1024]; q8_product<GLU>(w, x, out, a, part, g, lane, sg); }
Q8(experts_q8, false)
Q8(experts_q8_glu, true)

// ---------------------------------------------------------------- router, choice and the list of work
// Router (FP32, 2048 -> 256). A thread group has 4 outputs, each of its 4 SIMD groups a quarter of the inputs, loaded once for all 4. The last group has the shared expert's gate, one output with its own weights.
kernel void experts_router(device const float4 * w [[buffer(1)]], device const float4 * shared [[buffer(2)]], device const float4 * x [[buffer(3)]], device float * out [[buffer(4)]], device float * gate [[buffer(5)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[4][32];
    const bool last = g == 64; device const float4 * v = (last ? shared : w + g*4*512) + sg*128 + lane; const uint pitch = last ? 0 : 512;
    float sum[4][8]; FOR_UNROLL (short o = 0; o < 4; ++o) FOR_UNROLL (short t = 0; t < 8; ++t) sum[o][t] = 0;
    FOR_UNROLL (short k = 0; k < 4; ++k) {
        float4 a[4]; FOR_UNROLL (short o = 0; o < 4; ++o) a[o] = v[o*pitch + k*32];
        FOR_UNROLL (short t = 0; t < 8; ++t) if (t < rows) { const float4 y = x[t*512 + sg*128 + k*32 + lane]; FOR_UNROLL (short o = 0; o < 4; ++o) sum[o][t] += dot(a[o], y); }
    }
    FOR_UNROLL (short o = 0; o < 4; ++o) FOR_UNROLL (short t = 0; t < 8; ++t) if (t < rows) { const float s = simd_sum(sum[o][t]); if (!lane) part[sg][o*8 + t] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short o = lane/8, t = lane%8; if (sg || t >= rows) return;
    const float s = part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane];
    if (!last) out[t*256 + g*4 + o] = s; else if (!o) gate[t] = s;
}

// A pass: an expert, and one or two places that use it. A place is one of the 8 experts of a row of text. Experts with more users have several passes, one behind the other, so that the later ones find
// the weights in the cache.
struct Pass { uint expert, n, at[2]; };
struct List { uint count, unused[3]; Pass pass[64]; };

// One thread group, a SIMD group for each row of text. First the 8 best of 256, best first, and their shares: softmax over all, then divided by the sum of the chosen ones, is the same as softmax over the
// chosen ones. Then the list of passes, a thread for each place.
kernel void experts_choice(device const float * logits [[buffer(1)]], device List & list [[buffer(2)]], device float * share [[buffer(3)]], ushort lane [[thread_index_in_simdgroup]], ushort t [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint ids[64]; threadgroup uchar first[64], start[64];      // start: whether a pass begins at this place
    if (t < rows) {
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
    const short places = 8*rows, p = t*32 + lane; short before = 0, next = 64, front = 64;
    if (p < places) {
        const uint own = ids[p];
        for (short q = 0; q < places; ++q) if (ids[q] == own) { front = min(front, q); if (q < p) ++before; else if (q > p) next = min(next, q); }
        first[p] = front; start[p] = before%2 == 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p >= places) return;
    short all = 0, mine = 0; for (short q = 0; q < places; ++q) if (start[q]) { ++all; if (first[q] < front || (first[q] == front && q < p)) ++mine; }
    if (p == 0) list.count = all;
    if (start[p]) list.pass[mine] = Pass{ids[p], next < 64 ? 2u : 1u, {uint(p), uint(next < 64 ? next : p)}};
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
#define WEIGHT_ROWS(n) _Pragma("clang loop unroll(disable)") for (short r = 0; r < n; ++r)      // unrolled, it is slower

// Gate and up (IQ4_XS, 2048 -> 512) with SwiGLU: R outputs of both for M rows of text. A lane has 16 columns of every 512.
// FP16 ends at 65504: inputs are divided by 16, the results by 256. Largest result seen: 49,740 (JSON).
template<short M, short R, typename X> inline void glu(device const uint2 * gate, device const uint2 * up, device const X * x, device half * out, thread const uint * at, uint row, ushort lane) {
    const short j = (lane%16)/2, side = lane%2; const ushort low = 4*j, high = 12 + 2*j;
    float2 sum[R*M]; FOR_UNROLL (short i = 0; i < R*M; ++i) sum[i] = 0;
    uint from[M]; FOR_UNROLL (short m = 0; m < M; ++m) from[m] = (at[m]/8)*512 + (lane/16)*64 + j*8 + side*2;
    uint block = (row*8 + lane/16)*17;      // of 256 columns: 17 pairs of 32 bits, the factor and the scales, then two pairs for every 32 columns
    for (short b = 0; b < 4; ++b) {
        half4 y[M][4]; FOR_UNROLL (short m = 0; m < M; ++m) { FOR_UNROLL (short i = 0; i < 4; ++i) y[m][i] = half4(x[from[m] + i%2 + i/2*4]*(1/16.0f)); from[m] += 128; }
        WEIGHT_ROWS(R) {
            const uint first = block + r*136; float2 scale, part[M];
            FOR_UNROLL (short g = 0; g < 2; ++g) {
                device const uint2 * w = g ? up : gate; const uint2 head = w[first], code = w[first + 1 + 2*j + side];
                scale[g] = float(as_type<half2>(head.x).x)*float(short(((head.y >> low) & 15) | ((head.x >> high) & 48)) - 32);
                const Values a = iq4_take(code.x), c = iq4_take(code.y);
                FOR_UNROLL (short m = 0; m < M; ++m) part[m][g] = float(dot(a.low, y[m][0])) + float(dot(c.low, y[m][1])) + float(dot(a.high, y[m][2])) + float(dot(c.high, y[m][3]));
            }
            FOR_UNROLL (short m = 0; m < M; ++m) sum[r*M + m] = fma(scale, part[m], sum[r*M + m]);
        }
        block += 34;
    }
    float2 v = 0; FOR_UNROLL (short i = 0; i < R*M; ++i) { const float2 whole = simd_sum(sum[i]); v = select(v, whole, lane == i); }
    v *= 128*16.0f;
    if (lane < R*M) out[at[lane%M]*512 + row + lane/M] = half(clamp(silu(v.x)*v.y*(1/256.0f), -272.0f, 272.0f));      // 16 times this times a code of 15 still fits
}
// Groups: 512/R outputs x half of the places. So a group has one or two passes, and hardly any group has none.
template<short R, typename X> kernel void experts_glu(device const char * gate [[buffer(1)]], device const char * up [[buffer(2)]], device const X * x [[buffer(3)]], device const List & list [[buffer(4)]], device half * out [[buffer(5)]],
        uint2 g [[threadgroup_position_in_grid]], uint2 all [[threadgroups_per_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    for (uint i = g.y; i < list.count; i += all.y) {
        const Pass m = list.pass[i]; const ulong skip = ulong(m.expert)*(512*1088); device const uint2 * a = (device const uint2 *) (gate + skip), * b = (device const uint2 *) (up + skip);
        if (m.n == 1) glu<1, R>(a, b, x, out, m.at, g.x*R, lane); else glu<2, R>(a, b, x, out, m.at, g.x*R, lane);
    }
}
typedef decltype(experts_glu<4, float4>) glu_wide; typedef decltype(experts_glu<4, half4>) glu_half;
template [[host_name("experts_glu_4")]] kernel glu_wide experts_glu<4, float4>;
template [[host_name("experts_glu_4h")]] kernel glu_half experts_glu<4, half4>;
template [[host_name("experts_glu_8h")]] kernel glu_half experts_glu<8, half4>;

// Down (Q4_K, 512 -> 2048), 2*Q outputs for M rows of text: 16 lanes share Q outputs, each has 32 columns. A block of 256 columns is 9 times 128 bits: factors and scales, then the codes.
template<short M, short Q> inline void down(device const uint4 * w, device const half4 * x, threadgroup float * out, thread const uint * at, uint row, ushort lane) {
    const short l = lane%16, part = l/2, side = l%2, part4 = part%4, upper = lane/16*Q; const ushort shift = 16*(part4%2); const bool high = part4 > 1;
    half4 y[M][8]; float2 total[M];
    FOR_UNROLL (short m = 0; m < M; ++m) {
        const uint from = at[m]*128 + part*16 + side*4; float4 a = 0, b = 0;
        FOR_UNROLL (short i = 0; i < 4; ++i) { y[m][i] = x[from + i]; y[m][4 + i] = x[from + 8 + i]; a += float4(y[m][i]); b += float4(y[m][4 + i]); }
        total[m] = float2(dot(a, float4(1)), dot(b, float4(1)));
    }
    float sum[Q*M]; const uint first = ((row + upper)*2 + part/4)*9;
    WEIGHT_ROWS(Q) {
        const uint4 head = w[first + r*18], code = w[first + r*18 + 1 + 2*part4 + side]; half2 s[M]; FOR_UNROLL (short m = 0; m < M; ++m) s[m] = 0;
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            const uint2 c = uint2(code[i], code[i] >> 8);           // the code becomes the fraction of an FP16 number from 1024 on; then -8 to 7
            const half4 a = as_type<half4>((c & 0x000f000fu) | 0x64006400u) - 1032, b = (as_type<half4>((c & 0x00f000f0u) | 0x64006400u) - 1152)/16;
            FOR_UNROLL (short m = 0; m < M; ++m) { s[m].x += dot(a.xzyw, y[m][i]); s[m].y += dot(b.xzyw, y[m][4 + i]); }
        }
        const uint3 t = head.yzw >> shift;              // six bits each: the scale and the smallest value of both groups of 32 columns
        const uint scales = high ? (t.z & 0x0f0fu) | ((t.x >> 2) & 0x3030u) : t.x & 0x3f3fu, least = high ? ((t.z >> 4) & 0x0f0fu) | ((t.y >> 2) & 0x3030u) : t.y & 0x3f3fu;
        const float2 d = 256*float2(as_type<half2>(head.x)), by = d.x*float2(as_type<uchar4>(scales).xy), under = d.y*float2(as_type<uchar4>(least).xy) - 8*by;
        FOR_UNROLL (short m = 0; m < M; ++m) sum[r*M + m] = dot(by, float2(s[m])) - dot(under, total[m]);
    }
    FOR_UNROLL (short i = 0; i < Q*M; ++i) { float v = sum[i]; FOR_UNROLL (short k = 1; k < 16; k *= 2) v += simd_shuffle_xor(v, ushort(k)); if (l == i) out[at[i%M]*2*Q + upper + i/M] = v; }
}
// A thread group has 2*Q outputs of all chosen experts, a SIMD group one pass after the other. So their weighted sum needs no step of its own, and the shared expert is added on the way.
template<short Q> kernel void experts_down(device const char * weights [[buffer(1)]], device const half4 * x [[buffer(2)]], device const List & list [[buffer(3)]], device const float * by [[buffer(4)]],
        device const float * shared [[buffer(5)]], device const float * gate [[buffer(6)]], device float * out [[buffer(7)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort simds [[simdgroups_per_threadgroup]]) {
    threadgroup float part[64*2*Q];
    for (uint i = sg; i < list.count; i += simds) {
        const Pass m = list.pass[i]; device const uint4 * w = (device const uint4 *) (weights + ulong(m.expert)*(2048*288));
        if (m.n == 1) down<1, Q>(w, x, part, m.at, g*2*Q, lane); else down<2, Q>(w, x, part, m.at, g*2*Q, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int i = sg*32 + lane, t = i/(2*Q), o = i%(2*Q); if (t >= rows) return;
    float sum = 0; FOR_UNROLL (short k = 0; k < 8; ++k) sum += by[t*8 + k]*part[(t*8 + k)*2*Q + o];
    out[t*2048 + g*2*Q + o] = sum + shared[t*2048 + g*2*Q + o]/(1.0f + exp(-gate[t]));
}
typedef decltype(experts_down<4>) down_t;
template [[host_name("experts_down_8")]] kernel down_t experts_down<4>;
template [[host_name("experts_down_16")]] kernel down_t experts_down<8>;
#undef WEIGHT_ROWS
