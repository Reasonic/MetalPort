// Qwen4's output table, Q6_K in the file's order, FP32: 2,048 values to the scores of 248,320 tokens. Dots for up to 4 rows, tiles (8x8 matrices) for sets of 8. On an M5 see last_unit.metal.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
constant int WIDTH = 2048, TOKENS = 248320;
#include "qwen4/tiles.metalh"
#include "qwen4/q6.metalh"
constant int W = rows < 4 ? rows : 4, LINE = WIDTH/256*Q6::BYTES;
inline uint2 eight(device const uchar * at) { return as_type<uint2>(ushort4(*(device const packed_ushort4 *) at)); }

// A thread group has OUTS tokens, its SIMD groups take the blocks of 256 inputs in turns, a lane has 8 inputs of each. Groups: TOKENS/OUTS x passes of 4 rows
template<short OUTS, short GROUPS> kernel void last_dots(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * scores [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 parts[GROUPS][OUTS];
    const int first = at.y*4, token = at.x*OUTS;
    const short k = lane/4, from = lane%4*8;
    float4 sum[OUTS];
    EVERY (short o = 0; o < OUTS; ++o) sum[o] = 0;
    w += ulong(token)*LINE;
    x += first*WIDTH + k*32 + from;
    for (short b = sg; b < WIDTH/256; b += GROUPS) {
        float4 a[OUTS][2];
        EVERY (short o = 0; o < OUTS; ++o) {
            device const uchar * z = w + o*LINE + b*Q6::BYTES;
            const uint2 c = Q6::codes(eight(z + Q6::low(k) + from), eight(z + Q6::high(k) + from), k);
            const float f = *(device const half *) (z + Q6::ALL)*float(((device const char *) z)[Q6::SCALES + 2*k + from/16]);
            a[o][0] = f*(float4(as_type<uchar4>(c.x)) - 32); a[o][1] = f*(float4(as_type<uchar4>(c.y)) - 32);
        }
        EVERY (short t = 0; t < W; ++t) {
            device const float4 * y = (device const float4 *) (x + t*WIDTH + b*256);
            const float4 y0 = y[0], y1 = y[1];
            EVERY (short o = 0; o < OUTS; ++o) sum[o][t] += dot(a[o][0], y0) + dot(a[o][1], y1);
        }
    }
    EVERY (short o = 0; o < OUTS; ++o) { const float4 v = simd_sum(sum[o]); if (lane == 0) parts[sg][o] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg || lane >= OUTS*4 || first + lane%4 >= rows) return;
    float v = 0;
    EVERY (short i = 0; i < GROUPS; ++i) v += parts[i][lane/4][lane%4];
    scores[(first + lane%4)*TOKENS + token + lane/4] = v;
}
// Groups: TOKENS/8/TILES x sets of 8 rows. All codes of a block are loaded before the first product
template<short TILES, short GROUPS> kernel void last_tiles(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * scores [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[GROUPS][TILES][32];
    const int first = at.y*8, token = at.x*TILES*8;
    const short place = 4*fn_of(lane);
    const Inputs in(x, first, WIDTH, lane);
    simdgroup_float8x8 sum[TILES];
    EVERY (short t = 0; t < TILES; ++t) sum[t] = zero();
    for (short b = sg; b < WIDTH/256; b += GROUPS) {
        uint2 low[4][TILES], high[2][TILES]; float f[8][TILES];
        EVERY (short t = 0; t < TILES; ++t) {
            device const uchar * z = w + ulong(token + t*8 + fm_of(lane))*LINE + b*Q6::BYTES;
            EVERY (short i = 0; i < 4; ++i) low[i][t] = eight(z + 32*i + place);
            EVERY (short i = 0; i < 2; ++i) high[i][t] = eight(z + 128 + 32*i + place);
            const float d = *(device const half *) (z + Q6::ALL);
            EVERY (short k = 0; k < 8; ++k) f[k][t] = d*float(((device const char *) z)[Q6::SCALES + 2*k + place/16]);
        }
        EVERY (short k = 0; k < 8; ++k) {
            const float4 x0 = in.x[0][64*b + 8*k], x1 = in.x[1][64*b + 8*k];
            EVERY (short t = 0; t < TILES; ++t) {
                const uint2 c = Q6::codes(low[k/4*2 + k%2][t], high[k/4][t], k);
                const float4 m0 = f[k][t]*(float4(as_type<uchar4>(c.x)) - 32), m1 = f[k][t]*(float4(as_type<uchar4>(c.y)) - 32);
                EVERY (short s = 0; s < 4; ++s) simdgroup_multiply_accumulate(sum[t], held(m0[s], m1[s]), held(x0[s], x1[s]), sum[t]);
            }
        }
    }
    EVERY (short t = 0; t < TILES; ++t) parts[sg][t][lane] = float2(sum[t].thread_elements()[0], sum[t].thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= TILES) return;
    float2 v = 0;
    EVERY (short i = 0; i < GROUPS; ++i) v += parts[i][sg][lane];
    EVERY (short e = 0; e < 2; ++e) { const int row = first + fn_of(lane) + e; if (row < rows) scores[row*TOKENS + token + sg*8 + fm_of(lane)] = v[e]; }
}
#define NAMED(NAME, KERNEL, ...) template [[host_name(NAME)]] kernel decltype(KERNEL<__VA_ARGS__>) KERNEL<__VA_ARGS__>;
NAMED("last_dots_2_4", last_dots, 2, 4) NAMED("last_dots_4_4", last_dots, 4, 4) NAMED("last_dots_4_8", last_dots, 4, 8)
NAMED("last_tiles_2_8", last_tiles, 2, 8) NAMED("last_tiles_2_4", last_tiles, 2, 4) NAMED("last_tiles_1_8", last_tiles, 1, 8)
