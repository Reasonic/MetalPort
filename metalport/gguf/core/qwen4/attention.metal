// Qwen4's attention in the own engine, up to 8 rows over at most 2,048 stored tokens, for chips with SIMD matrices. Fast mode only: it adds up in another order than llama.cpp.
// Up to 2,048 tokens every row sees all tokens up to itself, so nothing is chosen and no mask is needed. The keys for choosing are stored all the same, for later.
// `Check` and `rows` come from core.metal.
#define GAP_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
constant float GAP_EPS = 1e-6f, GAP_BASE = 1e7f;      // of the norms and of the rotation, which turns the first 64 values of a head
// The row and the first of the two columns of an 8 x 8 matrix that a thread holds.
inline short2 gap_place(ushort l) { return short2(((l/4) & 4) + (l/2)%4, ((l/4) & 2)*2 + (l%2)*2); }
inline float2 gap_turn(int position, short i) { const float t = position*pow(GAP_BASE, -(i%32)/32.0f); return float2(cos(t), sin(t)); }
inline float gap_turned(float mine, float other, float2 t, short i) { return i < 32 ? mine*t.x - other*t.y : other*t.y + mine*t.x; }

// A tile: 8 outputs x 256 inputs of Q8_0 in 2,176 bytes, the same as in the file. First the codes, 4 times 16 bytes for each thread of a SIMD group, then 8 scales for each output.
// Matrix s of 32 inputs takes the inputs 4*n + s, so a thread loads its text as float4.
template<short N> struct gap_tile { uint4 code[N][4], scale[N]; };
template<short N> inline gap_tile<N> gap_fetch(device const uchar * w, uint at, short fm, short fn) {
    gap_tile<N> p;
    GAP_UNROLL (short t = 0; t < N; ++t) { device const uint4 * z = (device const uint4 *) (w + (at + t)*2176); GAP_UNROLL (short j = 0; j < 4; ++j) p.code[t][j] = z[j*32 + fm*4 + fn/2]; p.scale[t] = z[128 + fm]; }
    return p;
}
template<short N> inline void gap_add(thread const gap_tile<N> & p, device const float * x, int width, short fm, short fn, thread float (& sum)[N][2]) {
    device const float4 * y = (device const float4 *) x + fm;
    GAP_UNROLL (short u = 0; u < 8; ++u) {
        float4 v[2]; GAP_UNROLL (short e = 0; e < 2; ++e) v[e] = fn + e < rows ? y[(fn + e)*(width/4) + u*8] : float4(0);
        GAP_UNROLL (short t = 0; t < N; ++t) {
            simdgroup_float8x8 m = make_filled_simdgroup_matrix<float, 8>(0.0f); const uint2 c = u%2 ? p.code[t][u/2].zw : p.code[t][u/2].xy;
            GAP_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_half8x8 a; simdgroup_float8x8 b; const half2 f = half2(as_type<char2>(ushort(c[s/2] >> (16*(s%2)))));
                GAP_UNROLL (short e = 0; e < 2; ++e) { a.thread_elements()[e] = f[e]; b.thread_elements()[e] = v[e][s]; }
                simdgroup_multiply_accumulate(m, a, b, m);
            }
            const float d = as_type<half2>(p.scale[t][u/2])[u%2]; GAP_UNROLL (short e = 0; e < 2; ++e) sum[t][e] = fma(d, m.thread_elements()[e], sum[t][e]);
        }
    }
}
// IN inputs, N*8 outputs a thread group, a SIMD group takes B*256 inputs. The output of row r goes to row r (+ stored) of `out`.
struct gap_product_args { int outputs, store; };
template<short N, short B, int IN, class To> kernel void gap_product(constant Check & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device To * out [[buffer(3)]], constant gap_product_args & o [[buffer(30)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort id [[thread_index_in_threadgroup]]) {
    constexpr short SGS = IN/256/B; threadgroup float part[SGS][N*8][8]; const short2 at = gap_place(lane); gap_tile<N> p[B];
    GAP_UNROLL (short b = 0; b < B; ++b) p[b] = gap_fetch<N>(w, (g*(IN/256) + sg*B + b)*N, at.x, at.y);
#if GAP_READ
    uint4 all = 0; GAP_UNROLL (short b = 0; b < B; ++b) GAP_UNROLL (short t = 0; t < N; ++t) { all ^= p[b].scale[t]; GAP_UNROLL (short j = 0; j < 4; ++j) all ^= p[b].code[t][j]; }
    if (all.x == 0x12345678u && all.y == 7 && all.z == all.w) out[0] = To(1);
#else
    float sum[N][2]; GAP_UNROLL (short t = 0; t < N; ++t) sum[t][0] = sum[t][1] = 0;
    GAP_UNROLL (short b = 0; b < B; ++b) gap_add<N>(p[b], x + (sg*B + b)*256, IN, at.x, at.y, sum);
    GAP_UNROLL (short t = 0; t < N; ++t) GAP_UNROLL (short e = 0; e < 2; ++e) part[sg][t*8 + at.x][at.y + e] = sum[t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short i = id; i < N*8*rows; i += SGS*32) { const short r = i/(N*8), c = i%(N*8); float v = 0; GAP_UNROLL (short s = 0; s < SGS; ++s) v += part[s][c][r]; out[((o.store ? a.stored : 0) + r)*o.outputs + g*N*8 + c] = To(v); }
#endif
}
#define GAP_PRODUCT(N, B) \
template [[host_name("gap_query_" #N "_" #B)]] kernel decltype(gap_product<N, B, 2048, float>) gap_product<N, B, 2048, float>; \
template [[host_name("gap_value_" #N "_" #B)]] kernel decltype(gap_product<N, B, 2048, half>) gap_product<N, B, 2048, half>; \
template [[host_name("gap_output_" #N "_" #B)]] kernel decltype(gap_product<N, B, 4096, float>) gap_product<N, B, 4096, float>;
GAP_PRODUCT(2, 1)
#if GAP_ALL
GAP_PRODUCT(1, 1) GAP_PRODUCT(1, 2) GAP_PRODUCT(2, 2) GAP_PRODUCT(4, 1)
#endif
// The keys: a thread group of 16 SIMD groups has a whole head of 256, so it also norms, turns and stores them.
template<short N> kernel void gap_key(constant Check & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device const float * norm [[buffer(3)]], device half * out [[buffer(4)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float raw[8][256]; const short2 at = gap_place(lane);
    float sum[2][2] = {{0, 0}, {0, 0}}; uint4 all = 0;
    for (short b = 0; b < 8; ++b) {
        gap_tile<1> p[2]; GAP_UNROLL (short t = 0; t < 2; ++t) { const uint o = (g*16 + sg)*2 + t; p[t] = gap_fetch<1>(w, (o/N*8 + b)*N + o%N, at.x, at.y); }
#if GAP_READ
        GAP_UNROLL (short t = 0; t < 2; ++t) { all ^= p[t].scale[0]; GAP_UNROLL (short j = 0; j < 4; ++j) all ^= p[t].code[0][j]; }
#else
        GAP_UNROLL (short t = 0; t < 2; ++t) { float s[1][2] = {{sum[t][0], sum[t][1]}}; gap_add<1>(p[t], x + b*256, 2048, at.x, at.y, s); sum[t][0] = s[0][0]; sum[t][1] = s[0][1]; }
#endif
    }
#if GAP_READ
    if (all.x == 0x12345678u && all.y == 7 && all.z == all.w) out[0] = 1;
#else
    GAP_UNROLL (short t = 0; t < 2; ++t) GAP_UNROLL (short e = 0; e < 2; ++e) raw[at.y + e][(sg*2 + t)*8 + at.x] = sum[t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= rows) return;
    float s = 0; GAP_UNROLL (short j = 0; j < 8; ++j) { const float v = raw[sg][j*32 + lane]; s += v*v; }
    const float f = 1/sqrt(simd_sum(s)/256 + GAP_EPS); const int token = a.stored + sg; out += (token*2 + g)*256;
    GAP_UNROLL (short j = 0; j < 8; ++j) {
        const short i = j*32 + lane; float v = raw[sg][i]*f*norm[i];
        if (j < 2) v = gap_turned(v, raw[sg][i ^ 32]*f*norm[i ^ 32], gap_turn(a.first + sg, i), i);
        out[i] = half(v);
    }
#endif
}
template [[host_name("gap_key_2")]] kernel decltype(gap_key<2>) gap_key<2>;
#if GAP_ALL
template [[host_name("gap_key_1")]] kernel decltype(gap_key<1>) gap_key<1>; template [[host_name("gap_key_4")]] kernel decltype(gap_key<4>) gap_key<4>;
#endif
// The keys for choosing (BF16, 2048 x 128), as the product gives them. 8 SIMD groups, each with one output.
kernel void gap_index(constant Check & a [[buffer(0)]], device const ushort4 * w [[buffer(1)]], device const float4 * x [[buffer(2)]], device half * out [[buffer(3)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint o = g*8 + sg; w += o*512 + lane*16; x += lane*16; float sum[8]; GAP_UNROLL (short r = 0; r < 8; ++r) sum[r] = 0;
    ushort4 b[16]; GAP_UNROLL (short i = 0; i < 16; ++i) b[i] = w[i];
    for (short i = 0; i < 16; ++i) { const float4 v = as_type<float4>(uint4(b[i]) << 16); for (short r = 0; r < rows; ++r) sum[r] += dot(v, x[r*512 + i]); }
    for (short r = 0; r < rows; ++r) { const float v = simd_sum(sum[r]); if (lane == 0) out[(a.stored + r)*128 + o] = half(v); }
}
// The key of every block of 4 tokens that this check completes: mean, norm, turned to the place of its first token.
kernel void gap_block(constant Check & a [[buffer(0)]], device const half * index [[buffer(1)]], device const float * norm [[buffer(2)]], device half * out [[buffer(3)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = a.stored/4 + g; if (b*4 + 4 > a.stored + rows) return;
    index += b*512; out += b*128; float v[4], other[2], s = 0;
    GAP_UNROLL (short j = 0; j < 4; ++j) { const short i = j*32 + lane; v[j] = (((float(index[i]) + index[128 + i]) + index[256 + i]) + index[384 + i])*0.25f; s += v[j]*v[j]; }
    const float f = 1/sqrt(simd_sum(s)/128 + GAP_EPS);
    GAP_UNROLL (short j = 0; j < 4; ++j) v[j] *= f*norm[j*32 + lane];
    other[0] = v[1]; other[1] = v[0];
    GAP_UNROLL (short j = 0; j < 4; ++j) { const short i = j*32 + lane; out[i] = half(j < 2 ? gap_turned(v[j], other[j], gap_turn(a.first - a.stored + b*4, i), i) : v[j]); }
}
// Attention: a thread group of W SIMD groups takes all rows of one head and every parts-th chunk of 32 tokens. It norms and turns the queries itself.
template<short W> kernel void gap_attend(constant Check & a [[buffer(0)]], device const float * q [[buffer(1)]], device const float * norm [[buffer(2)]], device const half * k [[buffer(3)]], device const half * v [[buffer(4)]], device float * out [[buffer(5)]],
        uint2 at [[threadgroup_position_in_grid]], uint2 of [[threadgroups_per_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float all[W][8][32]; constexpr short N = 32/W; const int parts = of.x, total = a.stored + rows; const short from = sg*(256/W);
    const short2 place = gap_place(lane); const short row = place.x; q += at.y*512; k += at.y/8*256 + from; v += at.y/8*256 + from;
    float s = 0; { device const float4 * p = (device const float4 *) (q + lane%8*8192 + lane/8*64); GAP_UNROLL (short i = 0; i < 16; ++i) s += dot(p[i], p[i]); s += simd_shuffle_xor(s, 8); s += simd_shuffle_xor(s, 16); }
    const float f = 1/sqrt(simd_shuffle(s, ushort(row))/256 + GAP_EPS); q += row*8192;
    simdgroup_half8x8 in[N]; simdgroup_float8x8 res[N];
    GAP_UNROLL (short n = 0; n < N; ++n) {
        GAP_UNROLL (short e = 0; e < 2; ++e) {
            const short i = from + 8*n + place.y + e; float x = q[i]*norm[i]; if (i < 64) x = gap_turned(x, q[i ^ 32]*norm[i ^ 32], gap_turn(a.first + row, i), i);
            in[n].thread_elements()[e] = row < rows ? half(x*f) : 0.h;
        }
        res[n] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    float most[8], sum[8]; GAP_UNROLL (short r = 0; r < 8; ++r) { most[r] = -FLT_MAX/2; sum[r] = 0; }
    for (int c = at.x*32; c < total; c += parts*32) {
        GAP_UNROLL (short b = 0; b < 4; ++b) {
            simdgroup_float8x8 m = make_filled_simdgroup_matrix<float, 8>(0.0f);
            GAP_UNROLL (short n = 0; n < N; ++n) { simdgroup_half8x8 key; simdgroup_load(key, k + (c + 8*b)*512 + 8*n, 512, 0, true); simdgroup_multiply_accumulate(m, in[n], key, m); }
            simdgroup_store(m, all[sg][0] + 8*b, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p[8], keep[8]; bool less = false;
        GAP_UNROLL (short r = 0; r < 8; ++r) {
            float x = 0; GAP_UNROLL (short w = 0; w < W; ++w) x += all[w][r][lane];
            x = r < rows && c + lane <= int(a.stored) + r ? x/16 : -FLT_MAX/2;
            const float top = max(most[r], simd_max(x)); p[r] = exp(x - top); keep[r] = exp(most[r] - top); less = less || keep[r] != 1; sum[r] = sum[r]*keep[r] + simd_sum(p[r]); most[r] = top;
        }
        if (less) { const float y = keep[row]; GAP_UNROLL (short n = 0; n < N; ++n) { res[n].thread_elements()[0] *= y; res[n].thread_elements()[1] *= y; } }
        if (W > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
        GAP_UNROLL (short r = 0; r < 8; ++r) all[sg][r][lane] = p[r];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        GAP_UNROLL (short b = 0; b < 4; ++b) {
            simdgroup_float8x8 x; simdgroup_load(x, all[sg][0] + 8*b, 32);
            GAP_UNROLL (short n = 0; n < N; ++n) { simdgroup_half8x8 value; simdgroup_load(value, v + (c + 8*b)*512 + 8*n, 512); simdgroup_multiply_accumulate(res[n], x, value, res[n]); }
        }
        if (W > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out += (at.y*parts + at.x)*(8*256 + 16);
    GAP_UNROLL (short n = 0; n < N; ++n) simdgroup_store(res[n], out + from + 8*n, 256);
    if (sg == 0 && lane < 8) ((device float2 *) (out + 8*256))[lane] = float2(most[lane], sum[lane]);
}
template [[host_name("gap_attend_4")]] kernel decltype(gap_attend<4>) gap_attend<4>;
#if GAP_ALL
template [[host_name("gap_attend_2")]] kernel decltype(gap_attend<2>) gap_attend<2>; template [[host_name("gap_attend_8")]] kernel decltype(gap_attend<8>) gap_attend<8>;
#endif
// Joins the parts of a row and head and multiplies by its gate. 64 threads.
kernel void gap_join(constant Check & a [[buffer(0)]], device const float * in [[buffer(1)]], device const float4 * q [[buffer(2)]], device float4 * out [[buffer(3)]], constant int & parts [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    in += at.y*parts*(8*256 + 16); float2 end[16]; float top = -FLT_MAX/2, total = 0; float4 res = 0;
    for (int p = 0; p < parts; ++p) { end[p] = ((device const float2 *) (in + p*(8*256 + 16) + 8*256))[at.x]; top = max(top, end[p].x); }
    for (int p = 0; p < parts; ++p) { const float w = exp(end[p].x - top); total += w*end[p].y; res += w*((device const float4 *) (in + p*(8*256 + 16)))[at.x*64 + lane]; }
    out[(at.x*16 + at.y)*64 + lane] = res/total/(1 + exp(-q[(at.x*16 + at.y)*128 + 64 + lane]));
}
