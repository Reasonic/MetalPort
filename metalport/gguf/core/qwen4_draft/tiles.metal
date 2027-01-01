// Qwen4's draft with SIMD matrices, for chips without a matrix unit: 8-bit and BF16 products in the file's order, and attention in FP16. The steps are in tiles.mm.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
constant int WIDTH = 2048, HEADS = 16, SHARED = 2, BLOCK = 256, WINDOW = 2048, INNER = 6144, GROUPS = 128;
constant float EPS = 1e-6f, BASE = 1e7f;
#include "qwen4/tiles.metalh"

// out[row*to + output] = weights times x[row*from ...]. A thread group has 8 outputs of 8 rows, its 16 SIMD groups take the inputs in turns. Groups: outputs/8 x sets of 8 rows
struct Q8 { int inputs, from, to; };
kernel void qdraft_q8_tiles(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]], constant Q8 & a [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[16][1][32];
    const int first = at.y*8;
    simdgroup_float8x8 sum = q8_tile(w + ulong(at.x*8 + fm_of(lane))*(a.inputs/32*34), Inputs(x, first, a.from, lane), sg, 16, a.inputs/32, lane);
    parts[sg][0][lane] = float2(sum.thread_elements()[0], sum.thread_elements()[1]);
    tiles_end<1, 16>(parts, out + at.x*8, a.to, first, lane, sg);
}
// The five inputs of the target's layers at once: each has a fifth of the columns. Groups: WIDTH/8 x sets of 8 rows
kernel void qdraft_fuse_tiles(device const uchar * w [[buffer(1)]], device const float * x0 [[buffer(2)]], device const float * x1 [[buffer(3)]], device const float * x2 [[buffer(4)]], device const float * x3 [[buffer(5)]], device const float * x4 [[buffer(6)]],
        device float * out [[buffer(7)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[16][1][32];
    const int first = at.y*8;
    device const float * x[5] = {x0, x1, x2, x3, x4};
    w += ulong(at.x*8 + fm_of(lane))*(5*WIDTH/32*34);
    float2 v = 0;
    for (short k = 0; k < 5; ++k) { simdgroup_float8x8 sum = q8_tile(w + k*(WIDTH/32*34), Inputs(x[k], first, WIDTH, lane), sg, 16, WIDTH/32, lane); v += float2(sum.thread_elements()[0], sum.thread_elements()[1]); }
    parts[sg][0][lane] = v;
    tiles_end<1, 16>(parts, out + at.x*8, WIDTH, first, lane, sg);
}
// SiLU(gate)*up, 8 outputs of both. Groups: INNER/8 x sets of 8 rows
kernel void qdraft_glu_tiles(device const uchar * gate [[buffer(1)]], device const uchar * up [[buffer(2)]], device const float * x [[buffer(3)]], device float * out [[buffer(4)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[16][2][32];
    const int first = at.y*8;
    const Inputs in(x, first, WIDTH, lane);
    const ulong row = ulong(at.x*8 + fm_of(lane))*(WIDTH/32*34);
    simdgroup_float8x8 a = q8_tile(gate + row, in, sg, 16, WIDTH/32, lane), b = q8_tile(up + row, in, sg, 16, WIDTH/32, lane);
    parts[sg][0][lane] = float2(a.thread_elements()[0], a.thread_elements()[1]); parts[sg][1][lane] = float2(b.thread_elements()[0], b.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    float2 g = 0, u = 0;
    EVERY (short i = 0; i < 16; ++i) { g += parts[i][0][lane]; u += parts[i][1][lane]; }
    g = g/(1 + exp(-g))*u;
    EVERY (short e = 0; e < 2; ++e) { const int r = first + fn_of(lane) + e; if (r < rows) out[r*INNER + at.x*8 + fm_of(lane)] = g[e]; }
}
// BF16 weights, [outputs][WIDTH]. Groups: outputs/8 x sets of 8 rows, 8 SIMD groups
kernel void qdraft_bf16_tiles(device const ushort * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]], constant int & to [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[8][1][32];
    const int first = at.y*8;
    const Inputs in(x, first, WIDTH, lane);
    device const ushort4 * v = (device const ushort4 *) (w + (at.x*8 + fm_of(lane))*WIDTH) + fn_of(lane);
    simdgroup_float8x8 sum = zero();
    for (short b = sg; b < WIDTH/32; b += 8) {
        const float4 m0 = as_type<float4>(uint4(v[b*8]) << 16), m1 = as_type<float4>(uint4(v[b*8 + 1]) << 16), y0 = in.x[0][8*b], y1 = in.x[1][8*b];
        EVERY (short s = 0; s < 4; ++s) simdgroup_multiply_accumulate(sum, held(m0[s], m1[s]), held(y0[s], y1[s]), sum);
    }
    parts[sg][0][lane] = float2(sum.thread_elements()[0], sum.thread_elements()[1]);
    tiles_end<1, 8>(parts, out + at.x*8, to, first, lane, sg);
}

struct TableBlock { device half * at; };
inline short2 place_of(ushort l) { return short2(fm_of(l), fn_of(l)); }
// Queries and keys of the places normed and turned, values as they are, in FP16: [16 heads of q, 2 of k, 2 of v][16 rows][128]. Groups: 20 heads x rows
kernel void qdraft_ready(constant Check & c [[buffer(0)]], device const float * q [[buffer(1)]], device const float * k [[buffer(2)]], device const float * v [[buffer(3)]], device const float2 * q_norm [[buffer(4)]], device const float2 * k_norm [[buffer(5)]], device half2 * out [[buffer(6)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int head = at.x, row = at.y;
    const bool query = head < HEADS, value = head >= HEADS + SHARED;
    device const float2 * x = (device const float2 *) (query ? q + (row*HEADS + head)*128 : value ? v + (row*SHARED + head - HEADS - SHARED)*128 : k + (row*SHARED + head - HEADS)*128), * norm = query ? q_norm : k_norm;
    out += (head*16 + row)*64 + lane;
    const float2 a = x[lane], b = x[32 + lane];
    if (value) { out[0] = half2(a); out[32] = half2(b); return; }
    const float f = 1/sqrt(simd_sum(dot(a, a) + dot(b, b))/128 + EPS);
    const float2 u = a*f*norm[lane], w = b*f*norm[32 + lane], turn = float(c.first + row)*pow(float2(BASE), -float2(2*lane, 2*lane + 1)/64), cs = cos(turn), sn = sin(turn);
    out[0] = half2(u*cs - w*sn); out[32] = half2(u*sn + w*cs);
}
// As dt_look of muse_draft/tiles.metal, where the order of the values is explained, but causal, and out [row][head][128] is FP32. A score is at most 86 (tiles.mm), so exp(score - 20) and the
// sum of 2,048 of them stay inside FP32. Groups: 16 heads, 8 SIMD groups
inline short value_of(short i, short j) { return i/4*32 + j*4 + i%4; }
kernel void qdraft_look(constant Check & c [[buffer(0)]], device const half4 * own [[buffer(1)]], device const TableBlock * table [[buffer(2)]], device float4 * out [[buffer(3)]], constant int & layer [[buffer(30)]],
        uint head [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 part[8][8][32];
    threadgroup float ends[8][8];
    const short2 place = place_of(lane);
    const int shared = head/(HEADS/SHARED), row = place.x, stored = c.stored, low = max(0, int(c.first) + row - WINDOW + 1), lowest = max(0, int(c.first) - WINDOW + 1);
    simdgroup_half8x8 in[16];
    simdgroup_float8x8 res[16];
    { device const half4 * q = own + (head*16 + min(row, rows - 1))*32 + place.y;
      EVERY (short g = 0; g < 4; ++g) { const half4 one = q[g*8], two = q[g*8 + 1]; EVERY (short j = 0; j < 4; ++j) { in[g*4 + j].thread_elements()[0] = one[j]; in[g*4 + j].thread_elements()[1] = two[j]; res[g*4 + j] = zero(); } } }
    float sum = 0;
    #define EIGHT_TOKENS(K, V, SEEN) { \
        device const half4 * k_ = (K), * v_ = (V); \
        simdgroup_float8x8 x = zero(); \
        EVERY (short g = 0; g < 4; ++g) { const half4 one = k_[place.y*32 + g*8 + place.x], two = k_[(place.y + 1)*32 + g*8 + place.x]; \
            EVERY (short j = 0; j < 4; ++j) { simdgroup_half8x8 key; key.thread_elements()[0] = one[j]; key.thread_elements()[1] = two[j]; simdgroup_multiply_accumulate(x, in[g*4 + j], key, x); } } \
        EVERY (short e = 0; e < 2; ++e) { const int n = place.y + e; const float y = (SEEN) ? exp(x.thread_elements()[e]*0.08838834764831845f - 20) : 0; x.thread_elements()[e] = y; sum += y; } \
        EVERY (short g = 0; g < 4; ++g) { const half4 one = v_[place.x*32 + g*8 + place.y], two = v_[place.x*32 + g*8 + place.y + 1]; \
            EVERY (short j = 0; j < 4; ++j) { simdgroup_half8x8 value; value.thread_elements()[0] = one[j]; value.thread_elements()[1] = two[j]; simdgroup_multiply_accumulate(res[g*4 + j], x, value, res[g*4 + j]); } } }
    for (int chunk = lowest/32 + sg; chunk*32 < stored; chunk += 8) {
        device const half4 * k = (device const half4 *) table[chunk/(BLOCK/32)].at + ((layer*2*SHARED + shared)*BLOCK + chunk%(BLOCK/32)*32)*32, * v = k + SHARED*BLOCK*32;
        EVERY (short b = 0; b < 4; ++b) { const int first = chunk*32 + 8*b; EIGHT_TOKENS(k + 8*b*32, v + 8*b*32, first + n >= low && first + n < stored) }
    }
    if (sg == 0) { device const half4 * k = own + (HEADS + shared)*16*32; EIGHT_TOKENS(k, k + SHARED*16*32, n <= row) }
    sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 8);
    const float w = sum > 0 ? 1/sum : 0;
    EVERY (short i = 0; i < 16; ++i) EVERY (short e = 0; e < 2; ++e) ((threadgroup half *) part[sg][place.x])[value_of(i, place.y + e)] = half(res[i].thread_elements()[e]*w);
    if (place.y == 0) ends[sg][place.x] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= rows) return;
    float4 v = 0; float all = 0;
    EVERY (short p = 0; p < 8; ++p) { const float e = ends[p][sg]; all += e; v += e*float4(part[p][sg][lane]); }
    out[(sg*HEADS + head)*32 + lane] = v/all;
}
