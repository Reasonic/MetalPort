// The small table's scores, and the whole table's for a few words, on chips without a matrix unit. Both tables have the order q4.tiles16. See small.mm.
#include "q4_tiles16.metalh"
constant int WIDTH = 6656, TOKENS = 202048;
struct Small { int columns, numbers, eight, words, room; };

// A SIMD group makes the scores of 16 words alone, so nothing has to be added up between SIMD groups
template<short R> kernel void small_score(device const uchar * weights [[buffer(1)]], device const half * columns [[buffer(2)]], device const float * sums [[buffer(3)]], device half * scores [[buffer(4)]],
        constant Small & a [[buffer(30)]], uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    const int m = tg*groups + sg;
    if (m >= TOKENS/16) return;
    const Tiles16 w(weights, a.columns, TOKENS);
    const Rows<R> in(columns, sums, a.columns, lane);
    Results<R> res = {};
    for (int b = 0; b < w.blocks; ++b) multiply<R>(res, w, m*w.blocks + b, in, lane);
    FOR_UNROLL (short r = 0; r < R; ++r) FOR_UNROLL (short t = 0; t < 2; ++t) FOR_UNROLL (short e = 0; e < 2; ++e) {
        const int row = 8*r + fn_of(lane) + e;
        if (row < rows) scores[row*TOKENS + m*16 + 8*t + fm_of(lane)] = half(clamp(res.of[r][t][e], -65504.0f, 65504.0f));
    }
}
template [[host_name("small_score_8")]] kernel decltype(small_score<1>) small_score<1>;
template [[host_name("small_score_16")]] kernel decltype(small_score<2>) small_score<2>;

// exact[row][k] = factor*(weights of word list[row][k])*x, -INFINITY if there is no word. A SIMD group for one of them: groups of any number of SIMD groups x rows
kernel void small_exact(device const uchar * weights [[buffer(1)]], device const half * inputs [[buffer(2)]], device const float * factor [[buffer(3)]], device const float * sums [[buffer(4)]],
        device const uint * list [[buffer(5)]], device float * exact [[buffer(6)]], constant Small & a [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    const uint row = at.y, slot = at.x*groups + sg;
    if (slot >= uint(a.room)) return;
    const uint word = list[row*a.room + slot];
    if (word == ~0u) { if (lane == 0) exact[row*a.room + slot] = -INFINITY; return; }
    const Tiles16 w(weights, WIDTH, TOKENS);
    const int first = word/16*w.blocks, output = word%16, from = 8*(lane%4), place = lane_of(output%8, 2*(lane%4));
    device const half * x = inputs + row*WIDTH;
    float sum = 0;
    for (int i = lane/4; i < 4*w.blocks; i += 8) {              // 64 inputs for 4 threads
        const int b = i/4;
        const uint4 all = w.tile(first + b)[i%4*32 + place];
        const uint2 q = output < 8 ? all.xy : all.zw;
        const float2 pair = float2(w.pair(word, uint(b)));      // weight = pair.x*code - pair.y
        float s = 0;
        FOR_UNROLL (short p = 0; p < 2; ++p) {
            device const half4 * v = (device const half4 *) (x + 64*i + 32*p + from);
            s += dot(float4((uint4(q[p]) >> uint4(0, 4, 8, 12)) & 15), float4(v[0])) + dot(float4((uint4(q[p]) >> uint4(16, 20, 24, 28)) & 15), float4(v[1]));
        }
        sum += pair.x*s;
        if (i%4 == 0 && lane%4 == 0) sum -= pair.y*sums[row*w.blocks + b];
    }
    sum = simd_sum(sum)*factor[row];
    if (lane == 0) exact[row*a.room + slot] = sum;
}
