// Qwen4's experts in a piece of a prompt: products with whole weights, for the tiles that experts_long_sort makes. Scale and minimum go into the FP16 weights when they are opened, as in every other product of
// a piece. So nothing is scaled and added up again behind each 32 inputs, which took a fifth of down's time (gap's idea and kernel, 1 January 2027: 1,301 instead of 1,904 us a layer on an M4 Max).
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
#include "qwen4/piece.metalh"
#include "qwen4/experts_long.metalh"

// ---------------------------------------------------------------- down: Q4_K, 512 -> 2048. 4 SIMD groups share the inputs, each has 16 outputs, and a thread group 2 times 16
// A block of 144 bytes is 256 inputs: a scale and a minimum of all, 8 of each with 6 bits, then the codes, 32 bytes for 64 inputs with the second 32 in the high halves. One load is good for 128 inputs.
// The values between gate and down are divided by 256, so the weights are 256 times as large.
// V: what scale and minimum are kept in. In FP16 they are rounded themselves, and that error is the same for all 32 inputs they belong to. In FP32 only the finished weight is rounded
template<short T, typename V> struct Q4_K_of {
    enum { EACH = 4 };
    uint2 q[T][2]; V by[T], least[T];
    void load(device const uchar * at, int line, int n, ushort lane) {
        const short part = n/4%2;
        EVERY (short t = 0; t < T; ++t) {
            device const uchar * z = at + (8*t + fm_of(lane))*line + n/8*144;
            EVERY (short i = 0; i < 2; ++i) q[t][i] = eight(z + 16 + 64*part + 32*i + 4*fn_of(lane));
            const float2 all = 256*float2(*(device const half2 *) z);
            const uchar4 a = *(device const uchar4 *) (z + 4), b = *(device const uchar4 *) (z + 8), c = *(device const uchar4 *) (z + 12);
            by[t] = V(all.x*float4(part ? (c & 15) | ((a & 192) >> 2) : a & 63)); least[t] = V(all.y*float4(part ? (c >> 4) | ((b & 192) >> 2) : b & 63));
        }
    }
    void open(short g, thread half4 (& to)[T][2]) const {
        EVERY (short t = 0; t < T; ++t) {
            const uint2 code = (q[t][g/2] >> 4*(g%2)) & 0x0f0f0f0fu;
            to[t][0] = half4(fma(V(as_type<uchar4>(code.x)), V(by[t][g]), V(-least[t][g]))); to[t][1] = half4(fma(V(as_type<uchar4>(code.y)), V(by[t][g]), V(-least[t][g])));
        }
    }
};
template<short T> using Q4_K = Q4_K_of<T, half4>;
template<short T> using Q4_K_fine = Q4_K_of<T, float4>;
// Groups: 2048/32 x tiles of 8*R rows, 256 threads each
template<short R, template<short> class Q> kernel void experts_long_down(device const uchar * weights [[buffer(1)]], device const half * x [[buffer(2)]], device const Sorted & list [[buffer(3)]], device half * out [[buffer(4)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short T = 2, GROUPS = 4; constexpr int IN = 512, OUT = 2048, LINE = 288;
    threadgroup float2 parts[2][GROUPS][T*R][32];
    const Tile k = list.tile[R - 1][g.y]; const short side = sg/GROUPS, part = sg%GROUPS; const int output = g.x*32 + side*16;
    Rows<R> in(x, IN, lane);
    EVERY (short r = 0; r < R; ++r) EVERY (short e = 0; e < 2; ++e) in.x[r][e] = (device const half4 *) (x + ulong(k.at + min(uint(8*r + fn_of(lane) + e), k.n - 1))*IN) + fm_of(lane);       // behind the last row it again
    Sums<T, R> sum;
    multiply<Q>(sum, in, weights + ulong(k.expert)*(OUT*LINE) + output*LINE, LINE, part, GROUPS, IN, lane);
    share(sum, parts[side][part], lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = part; n < T*R; n += GROUPS) {
        const float2 v = clamp(total(parts[side], n, lane), -65504.0f, 65504.0f);
        const uint row = row_of<R>(n, lane); device half * to = out + ulong(k.at + row)*OUT + output + output_of<R>(n, lane);
        if (row < k.n) to[0] = half(v.x);
        if (row + 1 < k.n) to[OUT] = half(v.y);
    }
}
#define SIZES_OF_DOWN(NAME, Q) NAMED(NAME "_8", experts_long_down, 1, Q) NAMED(NAME "_16", experts_long_down, 2, Q) NAMED(NAME "_24", experts_long_down, 3, Q) NAMED(NAME "_32", experts_long_down, 4, Q)
SIZES_OF_DOWN("experts_long_down", Q4_K)
SIZES_OF_DOWN("experts_long_down_fine", Q4_K_fine)

// ---------------------------------------------------------------- gate and up: IQ4_XS, 2048 -> 512, with SwiGLU, 8*T outputs for a tile. A trial beside experts_long_glu
// The 16 values, divided by 128, for two codes at once: a byte holds both (the table is from llama.cpp, MIT)
#define ROW(b) half2(-127,b)/128,half2(-104,b)/128,half2(-83,b)/128,half2(-65,b)/128,half2(-49,b)/128,half2(-35,b)/128,half2(-22,b)/128,half2(-10,b)/128,half2(1,b)/128,half2(13,b)/128,half2(25,b)/128,half2(38,b)/128,half2(53,b)/128,half2(69,b)/128,half2(89,b)/128,half2(113,b)/128
constant half2 iq4_pairs[256] = {ROW(-127),ROW(-104),ROW(-83),ROW(-65),ROW(-49),ROW(-35),ROW(-22),ROW(-10),ROW(1),ROW(13),ROW(25),ROW(38),ROW(53),ROW(69),ROW(89),ROW(113)};
#undef ROW
template<short R, short T> kernel void experts_long_glu_whole(device const char * gate [[buffer(1)]], device const char * up [[buffer(2)]], device const half * x [[buffer(3)]], device const Sorted & list [[buffer(4)]], device half * out [[buffer(5)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[8][2*T*R][32];
    const Tile k = list.tile[R - 1][g.y]; const short fm = fm_of(lane), fn = fn_of(lane);
    Rows<R> in(x, 2048, lane);
    EVERY (short r = 0; r < R; ++r) EVERY (short e = 0; e < 2; ++e) in.x[r][e] = (device const half4 *) (x + ulong(list.row[k.at + min(uint(8*r + fn + e), k.n - 1)])*2048) + fm;
    const ulong skip = ulong(k.expert)*(512*1088) + (g.x*8*T + fm)*1088 + sg*136; device const uint2 * w[2] = {(device const uint2 *) (gate + skip), (device const uint2 *) (up + skip)};
    Sums<2*T, R> sum;
    for (short b = 0; b < 8; ++b) {
        half4 m[2*T][2];
        EVERY (short i = 0; i < 2*T; ++i) {
            device const uint2 * block = w[i/T] + i%T*1088; const uint2 head = block[0], q = block[1 + 2*b + fn/2%2];        // 8 lines of 1,088 bytes, in steps of 8 bytes
            const uchar4 code = as_type<uchar4>(fn >= 4 ? ((q.x >> 4) & 0x0f0f0f0fu) | (q.y & 0xf0f0f0f0u) : (q.x & 0x0f0f0f0fu) | ((q.y & 0x0f0f0f0fu) << 4));
            const half scale = half(128*float(as_type<half2>(head.x).x)*float(int(((head.y >> 4*b) & 15) | ((head.x >> (12 + 2*b)) & 48)) - 32));
            EVERY (short s = 0; s < 4; ++s) { const half2 v = iq4_pairs[code[s]]*scale; m[i][0][s] = v.x; m[i][1][s] = v.y; }
        }
        sum.add(m, in, sg*8 + b);
    }
    share(sum, parts[sg], lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= T*R) return;
    const float2 a = total(parts, sg, lane), b = total(parts, T*R + sg, lane), v = clamp(a/(1 + exp(-a))*b*(1/256.0f), -272.0f, 272.0f);
    const uint row = row_of<R>(sg, lane); device half * to = out + ulong(k.at + row)*512 + g.x*8*T + output_of<R>(sg, lane);
    if (row < k.n) to[0] = half(v.x);
    if (row + 1 < k.n) to[512] = half(v.y);
}
#define OUTPUTS(NAME, T) NAMED(NAME "_8", experts_long_glu_whole, 1, T) NAMED(NAME "_16", experts_long_glu_whole, 2, T) NAMED(NAME "_24", experts_long_glu_whole, 3, T) NAMED(NAME "_32", experts_long_glu_whole, 4, T)
OUTPUTS("experts_long_glu_whole8", 1)
OUTPUTS("experts_long_glu_whole16", 2)
