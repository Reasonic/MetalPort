// The two products of Qwen4's mix for pieces of a prompt on the matrix unit of an M5, see mix_piece.metal. Tiles of 16*SETS rows, see piece_unit.metalh.
#include "qwen4/piece_unit.metalh"
constant int WIDTH = 2048, STREAMS = 4, LOW = 256, ALL = STREAMS*WIDTH;

// Groups: 256/32 x tiles, 4 SIMD groups that take the inputs in turns
template<ushort SETS> kernel void mix_piece_down_unit(device const uchar * down [[buffer(1)]], device const half * normed [[buffer(2)]], device half * low [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float keep[GROUPS][SETS*16*32];
    const int first = at.y*16*SETS, output = at.x*32, line = ALL/32*34;
    multiply_unit<Q8_0, SETS>(keep[sg], down + output*line, line, normed + first*ALL, ALL, sg, GROUPS, ALL);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = id; n < short(SETS*16*32); n += GROUPS*32) {
        float v = 0;
        EVERY (short i = 0; i < GROUPS; ++i) v += keep[i][n];
        v /= STREAMS;
        low[(first + n/32)*LOW + output + n%32] = half(v/(1 + exp(-v)));
    }
}
// Groups: WIDTH/32 x tiles, a SIMD group for each stream
struct Up { uint full_too, half_too; };
template<ushort SETS> kernel void mix_piece_up_unit(device const uchar * up [[buffer(1)]], device const half * low [[buffer(2)]], device const half * normed [[buffer(3)]], device float * input [[buffer(4)]], device half * input16 [[buffer(5)]],
        constant Up & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float gate[STREAMS][SETS*16*32];
    const int first = at.y*16*SETS, column = at.x*32;
    multiply_unit<Q6_K, SETS>(gate[sg], up + (sg*WIDTH + column)*210, 210, low + first*LOW, LOW, 0, 1, LOW);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = id; n < short(SETS*16*32); n += STREAMS*32) {
        const int row = first + n/32, c = column + n%32;
        float v = 0;
        EVERY (short h = 0; h < STREAMS; ++h) v += float(normed[(row*STREAMS + h)*WIDTH + c])/(1 + exp(-gate[h][n]));
        v /= STREAMS;
        if (p.full_too) input[row*WIDTH + c] = v;
        if (p.half_too) input16[row*WIDTH + c] = half(v);
    }
}
NAMED("mix_piece_down_unit_16", mix_piece_down_unit, 1) NAMED("mix_piece_down_unit_32", mix_piece_down_unit, 2)
NAMED("mix_piece_up_unit_16", mix_piece_up_unit, 1) NAMED("mix_piece_up_unit_32", mix_piece_up_unit, 2)
