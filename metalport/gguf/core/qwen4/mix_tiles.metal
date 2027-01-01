// Qwen4's mix in 3 steps with 8x8 matrices, weights in the file's order, FP32. What it calculates is in qwen4_plain.metal. The best one for 5 rows and more on a chip without a matrix
// unit, as 8 rows take hardly longer than one.
//
// See tiles.metalh for the matrices.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
constant int WIDTH = 2048, STREAMS = 4, LOW = 256, OUTPUTS = 260, ALL = STREAMS*WIDTH, GROUPS = 16;
constant float EPS = 1e-6f;
#include "qwen4/tiles.metalh"

// The streams take what is owed, and get their norm. Groups: STREAMS x rows
kernel void mix_tiles_norm(device const float4 * streams [[buffer(1)]], device const float4 * owed [[buffer(2)]], device const float * amount [[buffer(3)]], device const float4 * gamma [[buffer(4)]],
        device float4 * added [[buffer(5)]], device float4 * normed [[buffer(6)]],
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
    EVERY (short i = 0; i < 4; ++i) { const int n = id + 128*i; normed[from + n] = v[i]*s*gamma[at.x*WIDTH/4 + n]; }
}

// 8,192 inputs to 256 values with SiLU and the 4 amounts. Groups: 33 times 8 outputs x sets of 8 rows, 16 SIMD groups that share the inputs
kernel void mix_tiles_down(device const uchar * down [[buffer(1)]], device const float * normed [[buffer(2)]], device float * low [[buffer(3)]], device float * next [[buffer(4)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[GROUPS][32];
    const int output = at.x*8 + fm_of(lane), first = at.y*8;
    device const uchar * w = down + min(output, OUTPUTS - 1)*(ALL/32*34);          // the last tile has only 4 outputs
    simdgroup_float8x8 sum = q8_tile(w, Inputs(normed, first, ALL, lane), sg, GROUPS, ALL/32, lane);
    parts[sg][lane] = float2(sum.thread_elements()[0], sum.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    float2 v = 0;
    EVERY (short i = 0; i < GROUPS; ++i) v += parts[i][lane];
    v /= STREAMS;
    EVERY (short e = 0; e < 2; ++e) {
        const int row = first + fn_of(lane) + e;
        if (row >= rows) continue;
        if (output < LOW) low[row*LOW + output] = v[e]/(1 + exp(-v[e])); else if (output < OUTPUTS) next[row*STREAMS + output - LOW] = v[e];
    }
}

// What the third step ends with: the mean of the gated streams for a lane's two rows. gate[stream][row]: before the sigmoid
struct Up { uint half_too; };
inline void gated(thread const float2 (& gate)[STREAMS], device const float * normed, device float * input, device half * input16, bool half_too, int first, short fn, int column) {
    EVERY (short e = 0; e < 2; ++e) {
        const int row = first + fn + e;
        if (row >= rows) continue;
        float v = 0;
        EVERY (short h = 0; h < STREAMS; ++h) v += normed[(row*STREAMS + h)*WIDTH + column]/(1 + exp(-gate[h][e]));
        input[row*WIDTH + column] = v/STREAMS;
        if (half_too) input16[row*WIDTH + column] = half(v/STREAMS);
    }
}
// 256 values to a gate for each value of each stream, and the mean of the gated streams. Groups: 256 times 8 columns x sets of 8 rows, one SIMD group each.
// A line of Q6_K: 128 bytes of low bits, 64 of high bits, 16 scales, and a scale of all
kernel void mix_tiles_up(device const uchar * up [[buffer(1)]], device const float * low [[buffer(2)]], device const float * normed [[buffer(3)]], device float * input [[buffer(4)]], device half * input16 [[buffer(5)]],
        constant Up & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const short fm = fm_of(lane), fn = fn_of(lane);
    const int column = at.x*8 + fm, first = at.y*8;
    const Inputs in(low, first, LOW, lane);
    simdgroup_float8x8 sum[STREAMS];
    EVERY (short h = 0; h < STREAMS; ++h) sum[h] = zero();
    EVERY (short part = 0; part < 2; ++part) {
        float4 x0[4], x1[4];
        EVERY (short g = 0; g < 4; ++g) { x0[g] = in.x[0][8*(4*part + g)]; x1[g] = in.x[1][8*(4*part + g)]; }
        EVERY (short h = 0; h < STREAMS; ++h) {
            device const uchar * w = up + (h*WIDTH + column)*210, * l = w + 64*part + 4*fn;
            device const char * scales = (device const char *) (w + 192 + 8*part + fn/4);
            const uint2 a = as_type<uint2>(ushort4(*(device const packed_ushort4 *) l)), b = as_type<uint2>(ushort4(*(device const packed_ushort4 *) (l + 32))), c = as_type<uint2>(ushort4(*(device const packed_ushort4 *) (w + 128 + 32*part + 4*fn)));
            const uint2 codes[4] = {(a & 0x0f0f0f0fu) | (c << 4 & 0x30303030u), (b & 0x0f0f0f0fu) | (c << 2 & 0x30303030u), (a >> 4 & 0x0f0f0f0fu) | (c & 0x30303030u), (b >> 4 & 0x0f0f0f0fu) | (c >> 2 & 0x30303030u)};
            EVERY (short g = 0; g < 4; ++g) {
                const float f = scales[2*g];
                const float4 m0 = f*(float4(as_type<uchar4>(codes[g].x)) - 32), m1 = f*(float4(as_type<uchar4>(codes[g].y)) - 32);
                EVERY (short s = 0; s < 4; ++s) simdgroup_multiply_accumulate(sum[h], held(m0[s], m1[s]), held(x0[g][s], x1[g][s]), sum[h]);
            }
        }
    }
    float2 gate[STREAMS];
    EVERY (short h = 0; h < STREAMS; ++h) gate[h] = float(*(device const half *) (up + (h*WIDTH + column)*210 + 208))*float2(sum[h].thread_elements()[0], sum[h].thread_elements()[1]);
    gated(gate, normed, input, input16, p.half_too, first, fn, column);
}
// The same with weights in Q8_0, which the last mix has
kernel void mix_tiles_up_q8(device const uchar * up [[buffer(1)]], device const float * low [[buffer(2)]], device const float * normed [[buffer(3)]], device float * input [[buffer(4)]], device half * input16 [[buffer(5)]],
        constant Up & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int column = at.x*8 + fm_of(lane), first = at.y*8;
    const Inputs in(low, first, LOW, lane);
    float2 gate[STREAMS];
    EVERY (short h = 0; h < STREAMS; ++h) { simdgroup_float8x8 sum = q8_tile(up + (h*WIDTH + column)*(LOW/32*34), in, 0, 1, LOW/32, lane); gate[h] = float2(sum.thread_elements()[0], sum.thread_elements()[1]); }
    gated(gate, normed, input, input16, p.half_too, first, fn_of(lane), column);
}
