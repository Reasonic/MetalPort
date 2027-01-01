// Qwen4's mix in 2 steps on the matrix unit of an M5, weights in the file's order. Fast mode: the inputs of both products and the weights are FP16, all sums are FP32. The unit always
// takes 16 rows, so the time hardly depends on their number.
//
// The norm of a stream needs the squares of all its 2,048 values, and the first product needs the norm. But a product doesn't care when it is scaled. So the
// first step makes everything from the values without the norm, in slabs of 512 columns of one stream: the new streams, a share of the squares, and a share of each output.
// The second step puts the 16 shares together, and a thread group of it has 32 columns of all 4 streams.
#include "q4_unit.metalh"
constant int WIDTH = 2048, STREAMS = 4, LOW = 256, OUTPUTS = 260, SLABS = 16, COLUMNS = 512;
constant float EPS = 1e-6f;

// What a lane holds of the unit's matrices: on the right 4 outputs (out) at 2 times 4 inputs (column), on the left 4 times 4 inputs (from) of a row
struct Hands {
    ushort out[4], column[2], from[4], row[4];
    template<class L, class R> Hands(thread const L & l, thread const R & r) {
        EVERY (ushort i = 0; i < 4; ++i) out[i] = r.get_multidimensional_index(ushort(4*i))[1];
        EVERY (ushort i = 0; i < 2; ++i) column[i] = r.get_multidimensional_index(ushort(16*i))[0];
        EVERY (ushort i = 0; i < 4; ++i) { const auto at = l.get_multidimensional_index(ushort(4*i)); from[i] = at[0]; row[i] = at[1]; }
    }
};

// Groups: 2 times 128 outputs x slabs. A SIMD group has 32 outputs. The first part also has the 4 amounts and writes the streams
kernel void mix_slab_unit(device const float * streams [[buffer(1)]], device const float * owed [[buffer(2)]], device const float * amount [[buffer(3)]], device const float * gamma [[buffer(4)]],
        device const uchar * down [[buffer(5)]], device float * added [[buffer(6)]], device float * parts [[buffer(7)]], device float * squares [[buffer(8)]], constant uint & amounts [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 x[16][COLUMNS/4];
    threadgroup float share[16][4], few[16][64];
    const int stream = at.y/4, from = at.y%4*COLUMNS, line = STREAMS*WIDTH/32*34;
    const float4 g = ((device const float4 *) (gamma + stream*WIDTH + from))[id];
    EVERY (short t = 0; t < 16; ++t) {
        if (t >= rows) { x[t][id] = 0; continue; }
        const int place = (t*STREAMS + stream)*WIDTH + from;
        const float4 v = ((device const float4 *) (streams + place))[id] + 2/(1 + exp(-amount[t*STREAMS + stream]))*((device const float4 *) (owed + t*WIDTH + from))[id];
        if (at.x == 0) ((device float4 *) (added + place))[id] = v;
        const float sum = simd_sum(dot(v, v));
        if (lane == 0) share[t][sg] = sum;
        x[t][id] = half4(v*g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (at.x == 0 && id < rows) squares[id*SLABS + at.y] = share[id][0] + share[id][1] + share[id][2] + share[id][3];

    device const uchar * w = down + at.y*(COLUMNS/32*34);
    Unit unit;
    auto l = unit.get_left_input_cooperative_tensor<half, half, float>();
    auto r = unit.get_right_input_cooperative_tensor<half, half, float>();
    auto c = unit.get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    const Hands have(l, r);
    EVERY (ushort i = 0; i < 16; ++i) c[i] = 0;
    const int first = at.x*128 + sg*32;
    for (short b = 0; b < COLUMNS/32; ++b) {
        EVERY (ushort i = 0; i < 4; ++i) { const half4 n = x[have.row[i]][b*8 + have.from[i]/4]; EVERY (ushort e = 0; e < 4; ++e) l[4*i + e] = n[e]; }
        EVERY (ushort i = 0; i < 4; ++i) {
            device const uchar * block = w + (first + have.out[i])*line + b*34;
            const half d = *(device const half *) block;
            EVERY (ushort j = 0; j < 2; ++j) {
                const half4 n = half4(as_type<char4>(ushort2(*(device const packed_ushort2 *) (block + 2 + have.column[j]))))*d;
                EVERY (ushort e = 0; e < 4; ++e) r[16*j + 4*i + e] = n[e];
            }
        }
        unit.run(l, r, c);
    }
    EVERY (ushort i = 0; i < 16; ++i) { const auto to = c.get_multidimensional_index(i); if (int(to[1]) < rows) parts[(int(to[1])*OUTPUTS + first + int(to[0]))*SLABS + at.y] = c[i]; }
    if (!amounts || at.x) return;
    if (id < 64) {                                  // one block of 32 weights for a lane
        device const uchar * block = w + (LOW + id/16)*line + id%16*34;
        const float d = *(device const half *) block;
        float sum[16];
        EVERY (short t = 0; t < 16; ++t) sum[t] = 0;
        EVERY (short i = 0; i < 8; ++i) { const float4 n = float4(as_type<char4>(ushort2(((device const packed_ushort2 *) (block + 2))[i]))); EVERY (short t = 0; t < 16; ++t) if (t < rows) sum[t] += dot(n, float4(x[t][id%16*8 + i])); }
        EVERY (short t = 0; t < 16; ++t) if (t < rows) few[t][id] = d*sum[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id < STREAMS*rows) { float sum = 0; EVERY (short i = 0; i < 16; ++i) sum += few[id/STREAMS][id%STREAMS*16 + i]; parts[((id/STREAMS)*OUTPUTS + LOW + id%STREAMS)*SLABS + at.y] = sum; }
}

struct Join { uint amounts, half_too; };
inline float whole(device const float4 * parts, int row, int output, float4 scale) {
    device const float4 * q = parts + (row*OUTPUTS + output)*4;
    return dot(scale, float4(dot(q[0], 1), dot(q[1], 1), dot(q[2], 1), dot(q[3], 1)))/STREAMS;
}
// Groups: 64 times 32 columns. A SIMD group has one stream
kernel void mix_join_unit(device const float4 * parts [[buffer(1)]], device const float4 * squares [[buffer(2)]], device const float * gamma [[buffer(3)]], device const uchar * up [[buffer(4)]], device const float * added [[buffer(5)]],
        device float * next [[buffer(6)]], device float * input [[buffer(7)]], device half * input16 [[buffer(8)]], constant Join & p [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 low[16][LOW/4];
    threadgroup float gate[STREAMS][16*32];
    threadgroup float4 scale[16];
    if (id < rows) { device const float4 * q = squares + id*4; scale[id] = 1/sqrt(float4(dot(q[0], 1), dot(q[1], 1), dot(q[2], 1), dot(q[3], 1))/WIDTH + EPS); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = id; n < 16*LOW/4; n += 128) {
        const short t = n/(LOW/4), i = n%(LOW/4);
        float4 v = 0;
        if (t < rows) { EVERY (short e = 0; e < 4; ++e) v[e] = whole(parts, t, 4*i + e, scale[t]); v = v/(1 + exp(-v)); }
        low[t][i] = half4(v);
    }
    if (p.amounts && at == 0 && id < STREAMS*rows) next[id] = whole(parts, id/STREAMS, LOW + id%STREAMS, scale[id/STREAMS]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Unit unit;
    auto l = unit.get_left_input_cooperative_tensor<half, half, float>();
    auto r = unit.get_right_input_cooperative_tensor<half, half, float>();
    auto c = unit.get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    const Hands have(l, r);
    EVERY (ushort i = 0; i < 16; ++i) c[i] = 0;
    device const uchar * w = up + (sg*WIDTH + at*32)*210;
    EVERY (short side = 0; side < 2; ++side) {          // 128 inputs each. Their bits lie in three places, so one fetch is good for two or four times 32 inputs
        uint a[2][4][2], h[4][2];
        EVERY (ushort i = 0; i < 4; ++i) EVERY (ushort j = 0; j < 2; ++j) {
            device const uchar * y = w + have.out[i]*210 + have.column[j];
            EVERY (short m = 0; m < 2; ++m) a[m][i][j] = as_type<uint>(ushort2(*(device const packed_ushort2 *) (y + 64*side + 32*m)));
            h[i][j] = as_type<uint>(ushort2(*(device const packed_ushort2 *) (y + 128 + 32*side)));
        }
        EVERY (short m = 0; m < 4; ++m) {
            EVERY (ushort i = 0; i < 4; ++i) { const half4 n = low[have.row[i]][side*32 + m*8 + have.from[i]/4]; EVERY (ushort e = 0; e < 4; ++e) l[4*i + e] = n[e]; }
            EVERY (ushort i = 0; i < 4; ++i) {
                device const uchar * y = w + have.out[i]*210;
                const float d = *(device const half *) (y + 208);
                EVERY (ushort j = 0; j < 2; ++j) {
                    const uint bits = a[m%2][i][j] >> (m < 2 ? 0 : 4) & 0x0f0f0f0fu, high = h[i][j];
                    const uint code = bits | ((m == 0 ? high << 4 : m == 1 ? high << 2 : m == 2 ? high : high >> 2) & 0x30303030u);
                    const half f = half(d*((device const char *) (y + 192))[8*side + 2*m + have.column[j]/16]);
                    const half4 n = (half4(as_type<uchar4>(code)) - 32)*f;
                    EVERY (ushort e = 0; e < 4; ++e) r[16*j + 4*i + e] = n[e];
                }
            }
            unit.run(l, r, c);
        }
    }
    EVERY (ushort i = 0; i < 16; ++i) { const auto to = c.get_multidimensional_index(i); gate[sg][int(to[1])*32 + int(to[0])] = c[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = id; n < rows*32; n += 128) {
        const int t = n/32, column = at*32 + n%32;
        float v = 0;
        EVERY (short s = 0; s < STREAMS; ++s) v += added[(t*STREAMS + s)*WIDTH + column]*scale[t][s]*gamma[s*WIDTH + column]/(1 + exp(-gate[s][n]));
        input[t*WIDTH + column] = v/STREAMS;
        if (p.half_too) input16[t*WIDTH + column] = half(v/STREAMS);
    }
}
