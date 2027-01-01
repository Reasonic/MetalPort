// piece.metal's whole products on the matrix unit of an M5. Tiles of 16 or 32 rows: the unit takes 16 in any case.
#include "qwen4/piece_unit.metalh"
struct Product { int inputs, from, to, line; };         // as in piece.metal
// Groups: outputs/32 x tiles of 16*SETS rows, 4 SIMD groups that take the inputs in turns
template<class Q, ushort SETS, class X> kernel void piece_product_unit(device const uchar * w [[buffer(1)]], device const X * x [[buffer(2)]], device float * out [[buffer(3)]], constant Product & p [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float keep[GROUPS][SETS*16*32];
    const int first = at.y*16*SETS, output = at.x*32;
    multiply_unit<Q, SETS>(keep[sg], w + ulong(output)*p.line, p.line, x + first*p.from, p.from, sg, GROUPS, p.inputs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = id; n < short(SETS*16*32); n += GROUPS*32) { float v = 0; EVERY (short i = 0; i < GROUPS; ++i) v += keep[i][n]; out[(first + n/32)*p.to + output + n%32] = v; }
}
NAMED("piece_unit_Q8_0_16", piece_product_unit, Q8_0, 1, half) NAMED("piece_unit_Q8_0_32", piece_product_unit, Q8_0, 2, half)
NAMED("piece_unit_Q6_K_16", piece_product_unit, Q6_K, 1, half) NAMED("piece_unit_Q6_K_32", piece_product_unit, Q6_K, 2, half)
NAMED("piece_unit_wide_BF16_16", piece_product_unit, BF16, 1, float) NAMED("piece_unit_wide_BF16_32", piece_product_unit, BF16, 2, float)
NAMED("piece_unit_Q5_K_16", piece_product_unit, Q5_K, 1, half) NAMED("piece_unit_Q5_K_32", piece_product_unit, Q5_K, 2, half)
