// Muse's feed-forward and its output table for 1 to 16 rows on chips with a matrix unit (M5). Weights in the order q4.rows32, inputs in FP16.
//
// A thread group makes 32 outputs of all rows. Its SIMD groups take the inputs in turns, 64 each time, and add up their shares at the end. The
// 4-bit codes become FP16 weights by moving bits: a code as FP16 is 8 + code/2. The products are of FP16 numbers, the sums are FP32. The unit says which
// lane holds which number; only that four neighbours of a lane are four inputs behind each other is taken for granted (fits in unit.mm asks for it).
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
typedef matmul2d<matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> Unit;
constant int WIDTH = 6656, INNER = 19968, TOKENS = 202048, PLACE = 4224, MOST = 16*32;
constant float SCALE = 0.1961161345243454f, CAP = 20;

struct Weights {        // 64 inputs of 32 outputs, as a lane needs them
    uint4 four[2]; half2 pair[4];
    void load(device const uchar * row, int g, thread const ushort (& column)[2], thread const ushort (& out)[4]) {
        device const uchar * place = row + g/4*PLACE;
        EVERY (short i = 0; i < 4; ++i) {
            const float2 s = float2(((device const half2 *) (place + 4096))[out[i]]);
            EVERY (short j = 0; j < 2; ++j) four[j][i] = *(device const uint *) (place + g%4*1024 + out[i]*32 + column[j]);
            pair[i] = half2(2*s.x, -16*s.x - s.y);
        }
    }
    half4 open(ushort i, short side) const {            // side: inputs 0 to 31, or 32 to 63
        const uint word = four[i/4][i%4], low = side ? word << 2 : word << 6, high = side ? word >> 6 : word >> 2;
        const half2 p = as_type<half2>((low & 0x03c003c0u) | 0x48004800u), q = as_type<half2>((high & 0x03c003c0u) | 0x48004800u);
        return fma(half4(p.x, q.x, p.y, q.y), half4(pair[i%4].x), half4(pair[i%4].y));
    }
};

// WAYS matrices at once, from and to (in 64 inputs) the part of their inputs that this thread group has. keep: [SIMD group][matrix][row][output]
template<short WAYS, ushort GROUPS>
inline void product(thread device const uchar * (& w)[WAYS], device const half * x, int K, int from, int to, threadgroup float * keep, ushort group) {
    Unit unit;
    auto l = unit.get_left_input_cooperative_tensor<half, half, float>();
    auto r = unit.get_right_input_cooperative_tensor<half, half, float>();
    auto c0 = unit.get_destination_cooperative_tensor<decltype(l), decltype(r), float>(), c1 = unit.get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    ushort column[2], out[4];
    EVERY (ushort i = 0; i < 4; ++i) out[i] = r.get_multidimensional_index(ushort(4*i))[1];
    EVERY (ushort i = 0; i < 2; ++i) column[i] = r.get_multidimensional_index(ushort(16*i))[0];
    device const half * in[4]; bool live[4];
    EVERY (ushort k = 0; k < 4; ++k) { const auto at = l.get_multidimensional_index(ushort(4*k)); live[k] = int(at[1]) < rows; in[k] = x + (live[k] ? int(at[1]) : 0)*K + int(at[0]); }
    EVERY (ushort i = 0; i < 16; ++i) { c0[i] = 0; c1[i] = 0; }
    for (int g = from + group; g < to; g += GROUPS) {
        Weights v[WAYS];
        EVERY (short m = 0; m < WAYS; ++m) v[m].load(w[m], g, column, out);
        EVERY (short side = 0; side < 2; ++side) {
            EVERY (ushort k = 0; k < 4; ++k) { const half4 n = live[k] ? *(device const half4 *) (in[k] + 64*g + 32*side) : half4(0); EVERY (ushort e = 0; e < 4; ++e) l[4*k + e] = n[e]; }
            EVERY (short m = 0; m < WAYS; ++m) {
                EVERY (ushort i = 0; i < 8; ++i) { const half4 n = v[m].open(i, side); EVERY (ushort e = 0; e < 4; ++e) r[4*i + e] = n[e]; }
                if (m) unit.run(l, r, c1); else unit.run(l, r, c0);
            }
        }
    }
    keep += group*WAYS*MOST;
    EVERY (ushort i = 0; i < 16; ++i) { const auto at = c0.get_multidimensional_index(i); const int n = int(at[1])*32 + int(at[0]); keep[n] = c0[i]; if (WAYS > 1) keep[MOST + n] = c1[i]; }
}
#define PLACES uint tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]]
constant ushort GROUPS = 8;

// gate, up and silu(gate)*up in FP16 without a factor: feed.mm says why the values fit. Groups: INNER/32 of 256
kernel void muse_unit_open(device const uchar * gate [[buffer(1)]], device const uchar * up [[buffer(2)]], device const half * x [[buffer(3)]], device const float * factor [[buffer(4)]], device half * values [[buffer(5)]], PLACES) {
    threadgroup float part[GROUPS*2*MOST];
    device const uchar * w[2] = {gate + ulong(tg)*(WIDTH/256*PLACE), up + ulong(tg)*(WIDTH/256*PLACE)};
    product<2, GROUPS>(w, x, WIDTH, 0, WIDTH/64, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*GROUPS) {
        float2 v = 0;
        EVERY (ushort g = 0; g < GROUPS; ++g) v += float2(part[g*2*MOST + i], part[(g*2 + 1)*MOST + i]);
        v *= factor[i/32];
        values[i/32*INNER + tg*32 + i%32] = half(clamp(v.x/(1 + exp(-v.x))*v.y, -65504.0f, 65504.0f));
    }
}
// down. Groups: WIDTH/32 of 256
kernel void muse_unit_down(device const uchar * down [[buffer(1)]], device const half * x [[buffer(2)]], device float * owed [[buffer(3)]], PLACES) {
    threadgroup float part[GROUPS*MOST];
    device const uchar * w[1] = {down + ulong(tg)*(INNER/256*PLACE)};
    product<1, GROUPS>(w, x, INNER, 0, INNER/64, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*GROUPS) { float v = 0; EVERY (ushort g = 0; g < GROUPS; ++g) v += part[g*MOST + i]; owed[i/32*WIDTH + tg*32 + i%32] = v; }
}
// The output table with the soft limit, or the plain product. Groups: TOKENS/32 of 256
kernel void muse_unit_table(device const uchar * table [[buffer(1)]], device const half * x [[buffer(2)]], device const float * factor [[buffer(3)]], device float * scores [[buffer(4)]], constant uint & raw [[buffer(30)]], PLACES) {
    threadgroup float part[GROUPS*MOST];
    device const uchar * w[1] = {table + ulong(tg)*(WIDTH/256*PLACE)};
    product<1, GROUPS>(w, x, WIDTH, 0, WIDTH/64, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*GROUPS) {
        float v = 0;
        EVERY (ushort g = 0; g < GROUPS; ++g) v += part[g*MOST + i];
        v *= factor[i/32];
        scores[i/32*TOKENS + tg*32 + i%32] = raw ? v : CAP*precise::tanh(v*(SCALE/CAP));
    }
}
