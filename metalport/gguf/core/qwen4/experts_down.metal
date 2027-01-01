// Trial, not used by any way yet: another form of the experts' down (Q4_K, 512 -> 2048) for a tile of a piece. Same lists and places as experts_long_down, other order of the sums, weights rounded to FP16.
//   Scale and minimum go into the weights when they are opened, as in every other product of a piece. So nothing is scaled and added up again behind each 32 inputs, and the sums of the inputs aren't
//   read: they are twice as many bytes as the inputs themselves.
//   A SIMD group holds 32 inputs of its rows at a time instead of 64, and has 16 outputs instead of 32.
//   4 SIMD groups share the 512 inputs instead of 8, so half as many parts are added up at the end. A thread group still has 32 outputs: 2 times 16.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
#include "qwen4/piece.metalh"
// As in experts_long.metal
constant int PLACES = 1024*8, TILES = 512;
struct Tile { uint expert, at, n; };
struct Sorted { uint glu[4][3], down[4][3]; Tile tile[4][TILES]; uint row[PLACES], slot[PLACES]; };

// A block of 144 bytes is 256 inputs: a scale and a minimum of all, 8 of each with 6 bits, then the codes, 32 bytes for 64 inputs with the second 32 in the high halves. One load is good for 128 inputs.
// The values between gate and down are divided by 256, so the weights are 256 times as large
template<short T> struct Q4_K {
    enum { EACH = 4 };
    uint2 q[T][2]; half4 by[T], least[T];
    void load(device const uchar * at, int line, int n, ushort lane) {
        const short part = n/4%2;
        EVERY (short t = 0; t < T; ++t) {
            device const uchar * z = at + (8*t + fm_of(lane))*line + n/8*144;
            EVERY (short i = 0; i < 2; ++i) q[t][i] = eight(z + 16 + 64*part + 32*i + 4*fn_of(lane));
            const float2 all = 256*float2(*(device const half2 *) z);
            const uchar4 a = *(device const uchar4 *) (z + 4), b = *(device const uchar4 *) (z + 8), c = *(device const uchar4 *) (z + 12);
            by[t] = half4(all.x*float4(part ? (c & 15) | ((a & 192) >> 2) : a & 63)); least[t] = half4(all.y*float4(part ? (c >> 4) | ((b & 192) >> 2) : b & 63));
        }
    }
    void open(short g, thread half4 (& to)[T][2]) const {
        EVERY (short t = 0; t < T; ++t) {
            const uint2 code = (q[t][g/2] >> 4*(g%2)) & 0x0f0f0f0fu;
            to[t][0] = fma(half4(as_type<uchar4>(code.x)), by[t][g], -least[t][g]); to[t][1] = fma(half4(as_type<uchar4>(code.y)), by[t][g], -least[t][g]);
        }
    }
};
// Groups: 2048/32 x tiles of 8*R rows, 256 threads each
template<short R> kernel void experts_down_shared(device const uchar * weights [[buffer(1)]], device const half * x [[buffer(2)]], device const Sorted & list [[buffer(3)]], device half * out [[buffer(4)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short T = 2, GROUPS = 4; constexpr int IN = 512, OUT = 2048, LINE = 288;
    threadgroup float2 parts[2][GROUPS][T*R][32];
    const Tile k = list.tile[R - 1][g.y]; const short side = sg/GROUPS, part = sg%GROUPS; const int output = g.x*32 + side*16;
    Rows<R> in(x, IN, lane);
    EVERY (short r = 0; r < R; ++r) EVERY (short e = 0; e < 2; ++e) in.x[r][e] = (device const half4 *) (x + ulong(k.at + min(uint(8*r + fn_of(lane) + e), k.n - 1))*IN) + fm_of(lane);       // behind the last row it again
    Sums<T, R> sum;
    multiply<Q4_K>(sum, in, weights + ulong(k.expert)*(OUT*LINE) + output*LINE, LINE, part, GROUPS, IN, lane);
    share(sum, parts[side][part], lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = part; n < T*R; n += GROUPS) {
        const float2 v = clamp(total(parts[side], n, lane), -65504.0f, 65504.0f);
        const uint row = row_of<R>(n, lane); device half * to = out + ulong(k.at + row)*OUT + output + output_of<R>(n, lane);
        if (row < k.n) to[0] = half(v.x);
        if (row + 1 < k.n) to[OUT] = half(v.y);
    }
}
NAMED("experts_down_shared_8", experts_down_shared, 1) NAMED("experts_down_shared_16", experts_down_shared, 2) NAMED("experts_down_shared_24", experts_down_shared, 3) NAMED("experts_down_shared_32", experts_down_shared, 4)
