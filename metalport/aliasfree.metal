#include <metal_stdlib>
using namespace metal;

// One work item computes one downsampled point. The 12-tap interpolation
// has just six nonzero samples per phase. Both boundaries replicate.
kernel void alias_free(device float *out, device const float *x,
    device const float *up, device const float *down, device const float *alpha,
    device const float *beta, constant int &length, constant int &channels,
    uint idx [[thread_position_in_grid]]) {
    int row = int(idx) / length;
    int c = row % channels;
    int center = 2 * (int(idx) % length);
    float a = precise::exp(alpha[c]);
    float inv = 1.f / (precise::exp(beta[c]) + 1.e-9f);
    float sum = 0.f;
    for (int k = 0; k < 12; ++k) {
        int j = clamp(center + k - 5, 0, 2 * length - 1);
        int phase = (j + 5) & 1;
        float v = 0.f;
        for (int s = 0; s < 6; ++s) {
            int pos = clamp((j + 5) / 2 - s, 0, length - 1);
            v = fma(x[row * length + pos], up[phase + 2 * s], v);
        }
        v *= 2.f;
        float wave = precise::sin(a * v);
        sum = fma(down[k], v + wave * wave * inv, sum);
    }
    out[idx] = sum;
}
