#include <metal_stdlib>
using namespace metal;

// scales and biases arrive as the original BF16 bit patterns.
inline float q4_coefficient(ushort raw) {
    return as_type<float>(uint(raw) << 16);
}

// One group computes either one reference dot or two rows by four tokens.
// The same lane always visits the same packed words in the same order.
kernel void affine_q4(device const float4 *input,
                      device const uint *weight,
                      device const ushort *scales,
                      device const ushort *biases,
                      device float *out,
                      constant uint &rows,
                      constant uint &words,
                      constant uint &tokens,
                      uint tid [[thread_position_in_grid]]) {
    const uint group = tid / 32;
    const uint lane = tid % 32;
    const uint row_tiles = (rows + Q4_NR - 1) / Q4_NR;
    const uint first = (group % row_tiles) * Q4_NR;
    const uint batch = (group / row_tiles) * Q4_NT;
    float4 sums[Q4_NR][Q4_NT] = {};

    for (uint k = lane; k < words; k += 32) {
        float4 left[Q4_NT], right[Q4_NT];
        #pragma unroll
        for (uint t = 0; t < Q4_NT; ++t) {
#if Q4_FULL
            const uint token = batch + t;
#else
            const uint token = min(batch + t, tokens - 1);
#endif
            const uint x = 2 * (token * words + k);
            left[t] = input[x];
            right[t] = input[x + 1];
        }
        #pragma unroll
        for (uint r = 0; r < Q4_NR; ++r) {
#if Q4_FULL
            const uint row = first + r;
#else
            const uint row = min(first + r, rows - 1);
#endif
            const uint index = row * words + k;
            // A 64-feature affine group spans eight packed words.
            const float4 scale = float4(q4_coefficient(scales[index / 8]));
            const float4 bias = float4(q4_coefficient(biases[index / 8]));
            const uint4 bits = uint4(weight[index]);
            const float4 q0 = float4((bits >> uint4(0, 4, 8, 12)) & 15u);
            const float4 q1 = float4((bits >> uint4(16, 20, 24, 28)) & 15u);
            const float4 w0 = fma(q0, scale, bias);
            const float4 w1 = fma(q1, scale, bias);
            #pragma unroll
            for (uint t = 0; t < Q4_NT; ++t) {
                sums[r][t] = fma(w0, left[t], sums[r][t]);
                sums[r][t] = fma(w1, right[t], sums[r][t]);
            }
        }
    }

    #pragma unroll
    for (uint r = 0; r < Q4_NR; ++r) {
        #pragma unroll
        for (uint t = 0; t < Q4_NT; ++t) {
            const float4 v = sums[r][t];
            const float dot = simd_sum((v.x + v.y) + (v.z + v.w));
#if Q4_FULL
            if (lane == 0)
#else
            if (lane == 0 && first + r < rows && batch + t < tokens)
#endif
                out[(batch + t) * rows + first + r] = dot;
        }
    }
}
