// Qwen4's n-gram layer between its two products (piece.metal, piece_unit.metal), for 1 row up to a whole piece of a prompt. What it calculates is in qwen4_plain.metal. All values are FP32.
#include "qwen4_path.metalh"
constant int WIDTH = 2048, STREAMS = 4, GRAMS = 9, ALL = STREAMS*WIDTH;
constant float EPS = 1e-6f;
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)

// Copies the 9 rows before the check, which are in the chat. Groups: STREAMS x GRAMS
kernel void gram_piece_window(constant Check & c [[buffer(0)]], device const float4 * old [[buffer(1)]], device float4 * window [[buffer(2)]], uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]]) {
    EVERY (short i = 0; i < 4; ++i) { const int n = at.x*WIDTH/4 + id + 128*i; window[at.y*ALL/4 + n] = old[(c.kept + at.y)*ALL/4 + n]; }
}
// The stream with what is owed and with the token's value times the gate, and the row of the window. Groups: STREAMS x rows
kernel void gram_piece_gate(device const float4 * streams [[buffer(1)]], device const float4 * owed [[buffer(2)]], device const float * amount [[buffer(3)]], device const float4 * key [[buffer(4)]], device const float4 * value [[buffer(5)]],
        device const float4 * norm_key [[buffer(6)]], device const float4 * norm_query [[buffer(7)]], device const float4 * norm_conv [[buffer(8)]], device float4 * added [[buffer(9)]], device float4 * window [[buffer(10)]],
        uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 parts[4];
    const int from = (at.y*STREAMS + at.x)*WIDTH/4, own = at.y*WIDTH/4, part = at.x*WIDTH/4;
    const float f = 2/(1 + exp(-amount[at.y*STREAMS + at.x]));
    float4 h[4], v[4], sum = 0;             // squares of stream, key and value, and the product of the first two
    EVERY (short i = 0; i < 4; ++i) {
        const int n = id + 128*i;
        const float4 k = key[from + n];
        h[i] = fma(owed[own + n], f, streams[from + n]); v[i] = value[own + n];
        sum += float4(dot(h[i], h[i]), dot(k, k), dot(v[i], v[i]), dot(h[i]*norm_query[part + n], k*norm_key[part + n]));
    }
    sum = simd_sum(sum);
    if (lane == 0) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = parts[0] + parts[1] + parts[2] + parts[3];
    const float s = sum.w/sqrt((sum.x/WIDTH + EPS)*(sum.y/WIDTH + EPS)*WIDTH), gate = 1/(1 + exp(-sign(s)*sqrt(max(abs(s), 1e-6f))));
    const float scale = gate/sqrt(gate*gate*sum.z/WIDTH + EPS);
    EVERY (short i = 0; i < 4; ++i) { const int n = id + 128*i; added[from + n] = h[i] + v[i]*gate; window[GRAMS*ALL/4 + from + n] = v[i]*scale*norm_conv[part + n]; }
}
// Adds the convolution over the row itself and the 3rd, 6th and 9th before it. CHAIN: these are simply the rows above. Nothing is owed after this part. Groups: STREAMS x rows
template<bool CHAIN> kernel void gram_piece_conv(device const float4 * window [[buffer(1)]], device const half4 * filter [[buffer(2)]], device const Line * lines [[buffer(3)]], device float4 * added [[buffer(4)]], device float4 * owed [[buffer(5)]],
        uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]]) {
    int from[4];
    EVERY (short k = 0; k < 4; ++k) from[k] = (CHAIN ? GRAMS + int(at.y) - (3 - k)*3 : older(lines, at.y, (3 - k)*3, GRAMS))*ALL/4;
    EVERY (short i = 0; i < 4; ++i) {
        const int n = at.x*WIDTH/4 + id + 128*i;
        half4 f[4];
        EVERY (short j = 0; j < 4; ++j) f[j] = filter[4*n + j];
        float4 s = 0;
        EVERY (short k = 0; k < 4; ++k) s += window[from[k] + n]*float4(f[0][k], f[1][k], f[2][k], f[3][k]);
        added[at.y*ALL/4 + n] += s/(1 + exp(-s));
        if (at.x == 0) owed[at.y*WIDTH/4 + n] = 0;
    }
}
template [[host_name("gram_piece_conv")]] kernel decltype(gram_piece_conv<true>) gram_piece_conv<true>;
template [[host_name("gram_piece_conv_tree")]] kernel decltype(gram_piece_conv<false>) gram_piece_conv<false>;
// After a piece of more than 9 rows: the last 9 go to the front of the chat's window. Groups: STREAMS x GRAMS
kernel void gram_piece_front(constant Check & c [[buffer(0)]], device const float4 * window [[buffer(1)]], device float4 * front [[buffer(2)]], uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]]) {
    EVERY (short i = 0; i < 4; ++i) { const int n = at.x*WIDTH/4 + id + 128*i; front[at.y*ALL/4 + n] = window[(c.rows + at.y)*ALL/4 + n]; }
}
