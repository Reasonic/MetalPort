// One product of every layer for the Neural Engine: the delta net's input, 2,048 to 12,288 with Q5_K weights, or the attention's q, 2,048 to 8,192 with Q8_0, in the same models. neural.mm encodes the steps. Both sides have the same order of columns: of every 64, the two
// halves take turns. M4 Max, 512 tokens (t_handover): weights 0.18 ms, inputs 0.03 and the sums 0.1, in place of 2.35 for the product.
#include "qwen4/q5.metalh"
struct Hand { int inputs, outputs, wide; };      // outputs: of the model. wide: of this layer, the model's others mean nothing
#define EACH(x) _Pragma("clang loop unroll(full)") for (x)
static float2 neural_two(device const uchar * z, thread const Q5 & q, short k, ushort lane) {      // weight `lane` of the parts k and k + 1 of 32
    const uint high = z[Q5::HIGH + lane], low = z[Q5::LOW + k/2*32 + lane];
    const float2 a = q.pair(k), b = q.pair(k + 1);
    return float2(a.x*float((low & 15) | (high >> k & 1) << 4) - a.y, b.x*float((low >> 4) | (high >> (k + 1) & 1) << 4) - b.y);
}
// The INT8 step of each output's weights. Calculated once, when a model is loaded
kernel void neural_scales(device const uchar * w [[buffer(1)]], device float * scales [[buffer(2)]], constant Hand & p [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = at*8 + sg, blocks = p.inputs/256;
    float top = 0;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar * z = w + (ulong(row)*blocks + b)*Q5::BYTES;
        const Q5 q(z);
        EACH (short k = 0; k < 8; k += 2) { const float2 v = abs(neural_two(z, q, k, lane)); top = max(top, max(v.x, v.y)); }
    }
    top = simd_max(top);
    if (lane == 0) scales[row] = max(top, 1e-30f)/127;
}
// The weights as INT8. Groups of 8 outputs
kernel void neural_open(device const uchar * w [[buffer(1)]], device const float * scales [[buffer(2)]], device char2 * out [[buffer(3)]], constant Hand & p [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = at*8 + sg, blocks = p.inputs/256;
    const float more = 1/scales[row];
    out += ulong(row)*(p.inputs/2) + lane;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar * z = w + (ulong(row)*blocks + b)*Q5::BYTES;
        const Q5 q(z);
        EACH (short k = 0; k < 8; k += 2) out[b*128 + k*16] = char2(clamp(rint(neural_two(z, q, k, lane)*more), -127.f, 127.f));
    }
}
// Both for Q8_0, blocks of 32 inputs: a scale and 32 codes
static float2 neural_two8(device const uchar * z, ushort lane) { return float2(*(device const half *) z, *(device const half *) (z + 34))*float2(as_type<char>(z[2 + lane]), as_type<char>(z[36 + lane])); }
kernel void neural_scales_q8(device const uchar * w [[buffer(1)]], device float * scales [[buffer(2)]], constant Hand & p [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = at*8 + sg, pairs = p.inputs/64;
    float top = 0;
    for (uint b = 0; b < pairs; ++b) { const float2 v = abs(neural_two8(w + (ulong(row)*pairs + b)*68, lane)); top = max(top, max(v.x, v.y)); }
    top = simd_max(top);
    if (lane == 0) scales[row] = max(top, 1e-30f)/127;
}
kernel void neural_open_q8(device const uchar * w [[buffer(1)]], device const float * scales [[buffer(2)]], device char2 * out [[buffer(3)]], constant Hand & p [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = at*8 + sg, pairs = p.inputs/64;
    const float more = 1/scales[row];
    out += ulong(row)*(p.inputs/2) + lane;
    for (uint b = 0; b < pairs; ++b) out[b*32] = char2(clamp(rint(neural_two8(w + (ulong(row)*pairs + b)*68, lane)*more), -127.f, 127.f));
}
// A token as numbers of 15 bits with one step: a line with the high parts and one with the low ones
kernel void neural_inputs(device const half * x [[buffer(1)]], device char2 * out [[buffer(2)]], device float * steps [[buffer(3)]], constant Hand & p [[buffer(30)]],
        uint token [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int parts = p.inputs/64;
    x += ulong(token)*p.inputs + lane;
    device char2 * high = out + ulong(2*token)*(p.inputs/2) + lane, * low = high + p.inputs/2;
    half top = 0;
    for (int g = 0; g < parts; ++g) top = max(top, max(abs(x[64*g]), abs(x[64*g + 32])));
    const float step = max(float(simd_max(top)), 1e-30f)/16256, more = 1/step;
    for (int g = 0; g < parts; ++g) {
        const float2 v = clamp(rint(float2(x[64*g], x[64*g + 32])*more), -16256.f, 16256.f), h = rint(v/128);
        high[32*g] = char2(h);
        low[32*g]  = char2(v - 128*h);
    }
    if (lane == 0) steps[token] = step;
}
// Both sums of a token, which come times 2^-15. Groups: wide/256 x tokens
kernel void neural_add(device const float * steps [[buffer(1)]], device const float4 * scales [[buffer(2)]], device const half4 * sums [[buffer(3)]], device float4 * out [[buffer(4)]],
        constant Hand & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const float step = steps[at.y]*32768;
    device const half4 * high = sums + ulong(2*at.y)*(p.outputs/4), * low = high + p.outputs/4;
    out += ulong(at.y)*(p.wide/4);
    for (uint i = at.x*64 + lane; i < at.x*64 + 64; i += 32) out[i] = (float4(high[i])*128 + float4(low[i]))*step*scales[i];
}
