// A whole product for a piece of a prompt, for every part that wants nothing else: FP16 inputs, FP32 results, weights in the file's order. piece.h encodes it.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
#include "qwen4/piece.metalh"
struct Product { int inputs, from, to, line; };         // from, to: values from one row to the next of inputs and results. line: bytes of an output's weights
// Groups: outputs/16 x tiles of 8*R rows, 8 SIMD groups that take the inputs in turns
template<template<short> class Q, short R, class X> kernel void piece_product(device const uchar * w [[buffer(1)]], device const X * x [[buffer(2)]], device float * out [[buffer(3)]], constant Product & p [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short T = 2, GROUPS = 8;
    threadgroup float2 parts[GROUPS][T*R][32];
    const int first = at.y*8*R, output = at.x*8*T;
    const Rows<R, X> in(x + first*p.from, p.from, lane);
    Sums<T, R> sum;
    multiply<Q>(sum, in, w + ulong(output)*p.line, p.line, sg, GROUPS, p.inputs, lane);
    share(sum, parts[sg], lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short k = sg; k < T*R; k += GROUPS) {
        const float2 v = total(parts, k, lane);
        device float * to = out + (first + row_of<R>(k, lane))*p.to + output + output_of<R>(k, lane);
        to[0] = v.x; to[p.to] = v.y;
    }
}
NAMED("piece_Q8_0_8", piece_product, Q8_0, 1, half) NAMED("piece_Q8_0_16", piece_product, Q8_0, 2, half) NAMED("piece_Q8_0_24", piece_product, Q8_0, 3, half) NAMED("piece_Q8_0_32", piece_product, Q8_0, 4, half)
NAMED("piece_Q6_K_8", piece_product, Q6_K, 1, half) NAMED("piece_Q6_K_16", piece_product, Q6_K, 2, half) NAMED("piece_Q6_K_24", piece_product, Q6_K, 3, half) NAMED("piece_Q6_K_32", piece_product, Q6_K, 4, half)
NAMED("piece_wide_BF16_8", piece_product, BF16, 1, float) NAMED("piece_wide_BF16_16", piece_product, BF16, 2, float) NAMED("piece_wide_BF16_24", piece_product, BF16, 3, float) NAMED("piece_wide_BF16_32", piece_product, BF16, 4, float)
NAMED("piece_Q5_K_8", piece_product, Q5_K, 1, half) NAMED("piece_Q5_K_16", piece_product, Q5_K, 2, half) NAMED("piece_Q5_K_24", piece_product, Q5_K, 3, half) NAMED("piece_Q5_K_32", piece_product, Q5_K, 4, half)
