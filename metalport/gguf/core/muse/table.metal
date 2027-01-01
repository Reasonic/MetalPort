// The scores of all 202,048 tokens for 1 to 16 rows on chips without a matrix unit. The weights are in the order q4.tiles16.
#include "q4_tiles16.metalh"
constant int WIDTH = 6656, TOKENS = 202048;
constant ushort GROUPS = 8;         // SIMD groups of a thread group

// A thread group makes the scores of 16 tokens. Each SIMD group takes every eighth tile, then all shares are added.
struct Limit { float scale, cap; };                             // score = cap*tanh(scale*product/cap). cap 0: the product as it is
template<short R> kernel void muse_table(device const uchar * weights [[buffer(1)]], device const half * inputs [[buffer(2)]], device const float * factor [[buffer(3)]],
        device const float * sums [[buffer(4)]], device float * scores [[buffer(5)]], constant Limit & limit [[buffer(30)]],
        uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float shares[GROUPS][R*128];
    const Tiles16 w(weights, WIDTH, TOKENS);
    const Rows<R> in(inputs, sums, WIDTH, lane);
    Results<R> res = {};
    for (int b = sg; b < WIDTH/256; b += GROUPS) multiply<R>(res, w, tg*(WIDTH/256) + b, in, lane);
    FOR_UNROLL (short r = 0; r < R; ++r) FOR_UNROLL (short t = 0; t < 2; ++t) FOR_UNROLL (short e = 0; e < 2; ++e) shares[sg][place_of(r, t, lane) + e] = res.of[r][t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short row = 2*sg + lane/16, output = lane%16;         // a SIMD group: two rows
    if (row >= rows) return;
    float v = 0;
    FOR_UNROLL (ushort g = 0; g < GROUPS; ++g) v += shares[g][place(row, output)];
    v *= factor[row];
    scores[row*TOKENS + tg*16 + output] = limit.cap > 0 ? limit.cap*precise::tanh(v*(limit.scale/limit.cap)) : v;
}
template [[host_name("muse_table_8")]] kernel decltype(muse_table<1>) muse_table<1>;
template [[host_name("muse_table_16")]] kernel decltype(muse_table<2>) muse_table<2>;
