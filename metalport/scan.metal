#include <metal_stdlib>
using namespace metal;

// One 32-lane SIMD group per (batch, direction, feature).
// Each lane handles one time step. Compose affine maps in time order.
kernel void scan4(device float* out,
                  device const float* u, device const float* delta,
                  device const float* A, device const float* B,
                  device const float* C, device const float* D,
                  device const float* bias, constant int& length,
                  uint tid [[thread_position_in_grid]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tid / 32, channel = row % CHANNELS, group = row / PER_GROUP;
    float state[STATES] = {};
    for (uint base = 0; base < uint(length); base += 32) {
        uint t = base + lane;
        // For a partial last block, unused lanes cannot affect earlier ones.
        uint pos = min(t, uint(length - 1));
        uint idx = row * length + pos;
        float x = u[idx], v = delta[idx] + bias[channel];
        float e = precise::exp(-abs(v));
        float dt = max(v, 0.0f) + (e < 0.005f ? e * (1.0f - e * (0.5f - e / 3.0f)) : precise::log(1.0f + e));
        float result = D[channel] * x;
        for (uint k = 0; k < STATES; ++k) {
            uint p = (group * STATES + k) * length + pos;
            float a = precise::exp(dt * A[channel * STATES + k]);
            float b = dt * x * B[p];
            for (ushort shift = 1; shift < 32; shift *= 2) {
                float left_a = simd_shuffle_up(a, shift);
                float left_b = simd_shuffle_up(b, shift);
                if (lane >= shift) {
                    b = fma(a, left_b, b);
                    a *= left_a;
                }
            }
            float h = fma(a, state[k], b);
            state[k] = simd_broadcast(h, 31);
            result = fma(h, C[p], result);
        }
        if (t < uint(length)) out[idx] = result;
    }
}
