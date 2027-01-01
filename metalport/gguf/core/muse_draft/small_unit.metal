// The small table's scores on chips with a matrix unit (M5). Its weights have the order q4.rows32. See small.mm; the exact scores are in small_exact_unit.metal.
#include "q4_unit.metalh"
constant int TOKENS = 202048;
constant ushort GROUPS = 8;
struct Small { int columns, numbers, eight, words, room; };

// A SIMD group makes the scores of 32 words alone, so nothing has to be added up between SIMD groups. Groups of 256
kernel void small_score_unit(device const uchar * table [[buffer(1)]], device const half * columns [[buffer(2)]], device half * scores [[buffer(3)]], constant Small & a [[buffer(30)]],
        uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float all[GROUPS*MOST];
    const int m = tg*GROUPS + sg;
    if (m >= TOKENS/32) return;
    threadgroup float * part = all + sg*MOST;
    device const uchar * w[1] = {table + ulong(m)*(a.columns/256*PLACE)};
    product<1, 1>(w, columns, a.columns, 0, a.columns/64, part, 0);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < rows; ++r) scores[r*TOKENS + m*32 + lane] = half(clamp(part[r*32 + lane], -65504.0f, 65504.0f));
}
