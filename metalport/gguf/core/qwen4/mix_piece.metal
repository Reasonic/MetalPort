// Qwen4's mix for pieces of a prompt, from 17 rows on, in three steps with 8x8 matrices. What it calculates is in qwen4_plain.metal. For chips without a matrix unit; an M5 takes the norm and the amounts from here.
// Fast mode: inputs and weights of both products are FP16, all sums are FP32. Tiles of 8*R rows, see piece.metalh.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
#include "qwen4/piece.metalh"
constant int WIDTH = 2048, STREAMS = 4, LOW = 256, ALL = STREAMS*WIDTH;
constant float EPS = 1e-6f;

// The streams take what is owed, and get their norm. Groups: STREAMS x rows
kernel void mix_piece_norm(device const float4 * streams [[buffer(1)]], device const float4 * owed [[buffer(2)]], device const float * amount [[buffer(3)]], device const float4 * gamma [[buffer(4)]],
        device float4 * added [[buffer(5)]], device half4 * normed [[buffer(6)]],
        uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float squares[4];
    const int from = (at.y*STREAMS + at.x)*WIDTH/4;
    const float f = 2/(1 + exp(-amount[at.y*STREAMS + at.x]));
    float4 v[4]; float sum = 0;
    EVERY (short i = 0; i < 4; ++i) { const int n = id + 128*i; v[i] = fma(owed[at.y*WIDTH/4 + n], f, streams[from + n]); added[from + n] = v[i]; sum += dot(v[i], v[i]); }
    sum = simd_sum(sum);
    if (lane == 0) squares[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = 1/sqrt((squares[0] + squares[1] + squares[2] + squares[3])/WIDTH + EPS);
    EVERY (short i = 0; i < 4; ++i) { const int n = id + 128*i; normed[from + n] = half4(v[i]*s*gamma[at.x*WIDTH/4 + n]); }
}

// 8,192 inputs to 256 values with SiLU. Groups: 256/16 x tiles, 8 SIMD groups that take the inputs in turns
template<short R> kernel void mix_piece_down(device const uchar * down [[buffer(1)]], device const half * normed [[buffer(2)]], device half * low [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short T = 2, GROUPS = 8;
    threadgroup float2 parts[GROUPS][T*R][32];
    const int first = at.y*8*R, output = at.x*8*T, line = ALL/32*34;
    const Rows<R> in(normed + first*ALL, ALL, lane);
    Sums<T, R> sum;
    multiply<Q8_0>(sum, in, down + output*line, line, sg, GROUPS, ALL, lane);
    share(sum, parts[sg], lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short k = sg; k < T*R; k += GROUPS) {
        const float2 v = total(parts, k, lane)/STREAMS;
        const half2 y = half2(v/(1 + exp(-v)));
        device half * to = low + (first + row_of<R>(k, lane))*LOW + output + output_of<R>(k, lane);
        to[0] = y.x; to[LOW] = y.y;
    }
}
// The 4 amounts for the coming block: the last 4 of the first product's outputs, one SIMD group each. Groups: rows
kernel void mix_piece_amounts(device const uchar * down [[buffer(1)]], device const half4 * normed [[buffer(2)]], device float * next [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    device const uchar * w = down + (LOW + sg)*(ALL/32*34);
    normed += row*(ALL/4);
    float sum = 0;
    for (short b = lane; b < ALL/32; b += 32) {
        device const uchar * block = w + b*34;
        float s = 0;
        EVERY (short i = 0; i < 8; ++i) s += dot(float4(as_type<char4>(ushort2(((device const packed_ushort2 *) (block + 2))[i]))), float4(normed[8*b + i]));
        sum += s*float(*(device const half *) block);
    }
    sum = simd_sum(sum);
    if (lane == 0) next[row*STREAMS + sg] = sum/STREAMS;
}

// 256 values to a gate for each value of each stream, and the mean of the gated streams. Groups: WIDTH/16 x tiles, a SIMD group for each stream
struct Up { uint full_too, half_too; };
template<short R> kernel void mix_piece_up(device const uchar * up [[buffer(1)]], device const half * low [[buffer(2)]], device const half * normed [[buffer(3)]], device float * input [[buffer(4)]], device half * input16 [[buffer(5)]],
        constant Up & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short T = 2;
    threadgroup float2 gate[STREAMS][T*R][32];
    const int first = at.y*8*R, column = at.x*8*T;
    const Rows<R> in(low + first*LOW, LOW, lane);
    Sums<T, R> sum;
    multiply<Q6_K>(sum, in, up + (sg*WIDTH + column)*210, 210, 0, 1, LOW, lane);
    share(sum, gate[sg], lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = id; n < 64*T*R; n += STREAMS*32) {
        const short o = n%(8*T), r = n/(8*T);
        const int row = first + r, c = column + o;
        float v = 0;
        EVERY (short h = 0; h < STREAMS; ++h) v += float(normed[(row*STREAMS + h)*WIDTH + c])/(1 + exp(-gate[h][o/8*R + r/8][lane_of(o%8, r%8)][r%2]));
        v /= STREAMS;
        if (p.full_too) input[row*WIDTH + c] = v;
        if (p.half_too) input16[row*WIDTH + c] = half(v);
    }
}
NAMED("mix_piece_down_8", mix_piece_down, 1) NAMED("mix_piece_down_16", mix_piece_down, 2) NAMED("mix_piece_down_24", mix_piece_down, 3) NAMED("mix_piece_down_32", mix_piece_down, 4)
NAMED("mix_piece_up_8", mix_piece_up, 1) NAMED("mix_piece_up_16", mix_piece_up, 2) NAMED("mix_piece_up_24", mix_piece_up, 3) NAMED("mix_piece_up_32", mix_piece_up, 4)
