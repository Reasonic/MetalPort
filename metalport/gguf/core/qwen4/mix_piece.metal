// Qwen4's mix for pieces of a prompt, from 17 rows on, on chips without a matrix unit: three steps with 8x8 matrices, weights in the file's order. What it calculates is in qwen4_plain.metal.
// Fast mode: inputs and weights of both products are FP16, all sums are FP32.
//
// A thread group has 8*R rows. So the weights are fetched and opened once for all of them, and an input is loaded once for 8*T outputs. `rows` is a multiple of 32: rows behind the last one
// are calculated too, there is room for them. See tiles.metalh for the matrices.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
constant int WIDTH = 2048, STREAMS = 4, LOW = 256, OUTPUTS = 260, ALL = STREAMS*WIDTH;
constant float EPS = 1e-6f;
#include "qwen4/tiles.metalh"
inline simdgroup_half8x8 short_held(half a, half b) { simdgroup_half8x8 m; m.thread_elements()[0] = a; m.thread_elements()[1] = b; return m; }
inline ushort lane_of(ushort m, ushort n) { return ((m & 3) << 1) | ((m & 4) << 2) | ((n >> 1) & 1) | ((n & 4) << 1); }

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

// What a lane loads of 8*R rows: two rows of each 8, at its four neighbours of every 32 inputs
template<short R> struct Rows {
    device const half4 * x[R][2];
    Rows(device const half * all, int line, ushort lane) { EVERY (short r = 0; r < R; ++r) EVERY (short e = 0; e < 2; ++e) x[r][e] = (device const half4 *) (all + (8*r + fn_of(lane) + e)*line) + fm_of(lane); }
};
template<short T, short R> struct Sums {
    simdgroup_float8x8 of[T][R];
    Sums() { EVERY (short t = 0; t < T; ++t) EVERY (short r = 0; r < R; ++r) of[t][r] = zero(); }
    void add(thread const half4 (& w)[T][2], thread const half4 (& x)[R][2]) {
        EVERY (short s = 0; s < 4; ++s) {
            simdgroup_half8x8 in[R];
            EVERY (short r = 0; r < R; ++r) in[r] = short_held(x[r][0][s], x[r][1][s]);
            EVERY (short t = 0; t < T; ++t) { const simdgroup_half8x8 m = short_held(w[t][0][s], w[t][1][s]); EVERY (short r = 0; r < R; ++r) simdgroup_multiply_accumulate(of[t][r], m, in[r], of[t][r]); }
        }
    }
};

// 8,192 inputs to 8*T outputs from p.from on: 256 values with SiLU, or the 4 amounts. Groups: outputs/(8*T) x rows/(8*R), GROUPS SIMD groups that take the inputs in turns
struct Down { uint from; };
template<short T, short R, short GROUPS> kernel void mix_piece_down(device const uchar * down [[buffer(1)]], device const half * normed [[buffer(2)]], device half * low [[buffer(3)]], device float * next [[buffer(4)]],
        constant Down & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[GROUPS][T*R][32];
    constexpr int LINE = ALL/32*34;
    const int first = at.y*8*R, output = p.from + at.x*8*T;
    const Rows<R> in(normed + first*ALL, ALL, lane);
    device const uchar * w[T];
    EVERY (short t = 0; t < T; ++t) w[t] = down + min(output + 8*t + fm_of(lane), OUTPUTS - 1)*LINE;
    Sums<T, R> sum;
    for (short b = sg; b < ALL/32; b += GROUPS) {
        half4 m[T][2], x[R][2];
        EVERY (short t = 0; t < T; ++t) {
            device const uchar * block = w[t] + b*34;
            const half d = *(device const half *) block;
            const ushort4 q = *(device const packed_ushort4 *) (block + 2 + 4*fn_of(lane));
            m[t][0] = d*half4(as_type<char4>(q.xy)); m[t][1] = d*half4(as_type<char4>(q.zw));
        }
        EVERY (short r = 0; r < R; ++r) EVERY (short e = 0; e < 2; ++e) x[r][e] = in.x[r][e][8*b];
        sum.add(m, x);
    }
    EVERY (short t = 0; t < T; ++t) EVERY (short r = 0; r < R; ++r) parts[sg][t*R + r][lane] = float2(sum.of[t][r].thread_elements()[0], sum.of[t][r].thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short k = sg; k < T*R; k += GROUPS) {
        float2 v = 0;
        EVERY (short i = 0; i < GROUPS; ++i) v += parts[i][k][lane];
        v /= STREAMS;
        const int o = output + k/R*8 + fm_of(lane), row = first + k%R*8 + fn_of(lane);
        if (o < LOW) { const half2 y = half2(v/(1 + exp(-v))); low[row*LOW + o] = y.x; low[(row + 1)*LOW + o] = y.y; }
        else if (o < OUTPUTS) { next[row*STREAMS + o - LOW] = v.x; next[(row + 1)*STREAMS + o - LOW] = v.y; }
    }
}

// 256 values to a gate for each value of each stream, and the mean of the gated streams. Groups: WIDTH/(8*T) x rows/(8*R), a SIMD group for each stream.
// A line of Q6_K: 128 bytes of low bits, 64 of high bits, 16 scales, and a scale of all
struct Up { uint half_too; };
template<short T, short R> kernel void mix_piece_up(device const uchar * up [[buffer(1)]], device const half * low [[buffer(2)]], device const half * normed [[buffer(3)]], device float * input [[buffer(4)]],
        device half * input16 [[buffer(5)]], constant Up & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 gate[STREAMS][T*R][32];
    const short fm = fm_of(lane), fn = fn_of(lane);
    const int first = at.y*8*R, column = at.x*8*T;
    const Rows<R> in(low + first*LOW, LOW, lane);
    Sums<T, R> sum;
    float d[T];
    EVERY (short t = 0; t < T; ++t) d[t] = *(device const half *) (up + (sg*WIDTH + column + 8*t + fm)*210 + 208);
    EVERY (short part = 0; part < 2; ++part) {
        uint2 codes[T][4]; half f[T][4];
        EVERY (short t = 0; t < T; ++t) {
            device const uchar * w = up + (sg*WIDTH + column + 8*t + fm)*210, * l = w + 64*part + 4*fn;
            device const char * scales = (device const char *) (w + 192 + 8*part + fn/4);
            const uint2 a = as_type<uint2>(ushort4(*(device const packed_ushort4 *) l)), b = as_type<uint2>(ushort4(*(device const packed_ushort4 *) (l + 32))), c = as_type<uint2>(ushort4(*(device const packed_ushort4 *) (w + 128 + 32*part + 4*fn)));
            codes[t][0] = (a & 0x0f0f0f0fu) | (c << 4 & 0x30303030u); codes[t][1] = (b & 0x0f0f0f0fu) | (c << 2 & 0x30303030u);
            codes[t][2] = (a >> 4 & 0x0f0f0f0fu) | (c & 0x30303030u); codes[t][3] = (b >> 4 & 0x0f0f0f0fu) | (c >> 2 & 0x30303030u);
            EVERY (short g = 0; g < 4; ++g) f[t][g] = scales[2*g];
        }
        EVERY (short g = 0; g < 4; ++g) {
            half4 m[T][2], x[R][2];
            // a scale of 8 bits times a code of 6 is at most 4,096. The line's own scale comes at the end
            EVERY (short t = 0; t < T; ++t) { m[t][0] = f[t][g]*(half4(as_type<uchar4>(codes[t][g].x)) - 32); m[t][1] = f[t][g]*(half4(as_type<uchar4>(codes[t][g].y)) - 32); }
            EVERY (short r = 0; r < R; ++r) EVERY (short e = 0; e < 2; ++e) x[r][e] = in.x[r][e][8*(4*part + g)];
            sum.add(m, x);
        }
    }
    EVERY (short t = 0; t < T; ++t) EVERY (short r = 0; r < R; ++r) gate[sg][t*R + r][lane] = d[t]*float2(sum.of[t][r].thread_elements()[0], sum.of[t][r].thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = id; n < 64*T*R; n += STREAMS*32) {
        const short o = n%(8*T), r = n/(8*T);
        const int row = first + r, c = column + o;
        float v = 0;
        EVERY (short h = 0; h < STREAMS; ++h) v += float(normed[(row*STREAMS + h)*WIDTH + c])/(1 + exp(-gate[h][o/8*R + r/8][lane_of(o%8, r%8)][r%2]));
        input[row*WIDTH + c] = v/STREAMS;
        if (p.half_too) input16[row*WIDTH + c] = half(v/STREAMS);
    }
}
#define NAMED(NAME, KERNEL, ...) template [[host_name(NAME)]] kernel decltype(KERNEL<__VA_ARGS__>) KERNEL<__VA_ARGS__>;
NAMED("mix_piece_down", mix_piece_down, 2, 4, 8)
NAMED("mix_piece_amounts", mix_piece_down, 1, 4, 8)
NAMED("mix_piece_up", mix_piece_up, 2, 4)
