// Qwen4's draft on the matrix unit of an M5: its 8-bit and BF16 products, weights in the file's order, FP16 inputs and weights, FP32 sums. The steps are in unit.mm, attention is that of tiles.metal.
#include "qwen4/unit.metalh"
constant int WIDTH = 2048, INNER = 6144;

// Q8_0 weights of output i, block b of 32 inputs, to the right matrix
#define RIGHT_Q8(r, have, w, pitch, b) EVERY (ushort i = 0; i < 4; ++i) { \
    device const uchar * z = (w) + have.out[i]*(pitch) + (b)*34; const half d = *(device const half *) z; \
    EVERY (ushort j = 0; j < 2; ++j) { const half4 n = d*half4(as_type<char4>(ushort2(*(device const packed_ushort2 *) (z + 2 + have.column[j])))); EVERY (ushort e = 0; e < 4; ++e) r[16*j + 4*i + e] = n[e]; } }

// Groups: outputs/32
struct Q8 { int inputs, from, to; };
kernel void qdraft_q8_unit(device const uchar * w [[buffer(1)]], device const half * x [[buffer(2)]], device float * out [[buffer(3)]], constant Q8 & a [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    BEGIN_UNIT(l, r, c, have)
    const int pitch = a.inputs/32*34;
    w += ulong(at)*32*pitch;
    for (int b = sg; b < a.inputs/32; b += GROUPS) { LEFT_INPUTS(l, have, x + b*32, a.from) RIGHT_Q8(r, have, w, pitch, b) unit.run(l, r, c); }
    SUM_UP(c, out + at*32, a.to)
}
// The five inputs of the target's layers, each in FP16 behind the other: [5][16][WIDTH]. Groups: WIDTH/32
kernel void qdraft_fuse_unit(device const uchar * w [[buffer(1)]], device const half * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    BEGIN_UNIT(l, r, c, have)
    constexpr int BLOCKS = WIDTH/32, PITCH = 5*BLOCKS*34;
    w += ulong(at)*32*PITCH;
    for (int b = sg; b < 5*BLOCKS; b += GROUPS) { LEFT_INPUTS(l, have, x + b/BLOCKS*16*WIDTH + b%BLOCKS*32, WIDTH) RIGHT_Q8(r, have, w, PITCH, b) unit.run(l, r, c); }
    SUM_UP(c, out + at*32, WIDTH)
}
// SiLU(gate)*up. SIMD groups 0 to 3 calculate the gate, 4 to 7 the other product. Groups: INNER/32, 8 SIMD groups
kernel void qdraft_glu_unit(device const uchar * gate [[buffer(1)]], device const uchar * up [[buffer(2)]], device const half * x [[buffer(3)]], device half * out [[buffer(4)]],
        uint at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort all [[simdgroup_index_in_threadgroup]]) {
    threadgroup float both[2][4][16*32];
    Unit unit;
    auto l = unit.get_left_input_cooperative_tensor<half, half, float>();
    auto r = unit.get_right_input_cooperative_tensor<half, half, float>();
    auto c = unit.get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    const Hands have(l, r);
    EVERY (ushort i = 0; i < 16; ++i) c[i] = 0;
    constexpr int PITCH = WIDTH/32*34;
    const ushort half_of = all/4, sg = all%4;
    device const uchar * w = (half_of ? up : gate) + ulong(at)*32*PITCH;
    for (int b = sg; b < WIDTH/32; b += 4) { LEFT_INPUTS(l, have, x + b*32, WIDTH) RIGHT_Q8(r, have, w, PITCH, b) unit.run(l, r, c); }
    EVERY (ushort i = 0; i < 16; ++i) { const auto to = c.get_multidimensional_index(i); both[half_of][sg][int(to[1])*32 + int(to[0])] = c[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int n = id; n < rows*32; n += 256) {
        float g = 0, u = 0;
        EVERY (short i = 0; i < 4; ++i) { g += both[0][i][n]; u += both[1][i][n]; }
        out[n/32*INNER + at*32 + n%32] = half(g/(1 + exp(-g))*u);
    }
}
// BF16 weights [outputs][WIDTH]. Groups: outputs/32
kernel void qdraft_bf16_unit(device const ushort * w [[buffer(1)]], device const half * x [[buffer(2)]], device float * out [[buffer(3)]], constant int & to_row [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    BEGIN_UNIT(l, r, c, have)
    w += ulong(at)*32*WIDTH;
    for (int b = sg; b < WIDTH/32; b += GROUPS) {
        LEFT_INPUTS(l, have, x + b*32, WIDTH)
        EVERY (ushort i = 0; i < 4; ++i) EVERY (ushort j = 0; j < 2; ++j) { const half4 n = half4(as_type<float4>(uint4(*(device const ushort4 *) (w + have.out[i]*WIDTH + b*32 + have.column[j])) << 16)); EVERY (ushort e = 0; e < 4; ++e) r[16*j + 4*i + e] = n[e]; }
        unit.run(l, r, c);
    }
    SUM_UP(c, out + at*32, to_row)
}
