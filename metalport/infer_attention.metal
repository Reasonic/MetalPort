#include <metal_stdlib>
using namespace metal;

// One writer per value and one normalizer writer per token and head.
// Negative infinity denotes an empty segment. Test its bits under fast math.
kernel void combine(device const T *a, device const float *sa,
                    device const T *b, device const float *sb,
                    device T *out, device float *state, constant int &width,
                    uint i [[thread_position_in_grid]]) {
    const uint row = i / uint(width);
    const float x = sa[row], y = sb[row];
    const bool left = as_type<uint>(x) != 0xff800000u;
    const bool right = as_type<uint>(y) != 0xff800000u;
    if (!left || !right) {
        out[i] = left ? a[i] : (right ? b[i] : T(0));
        if (i == row * uint(width)) state[row] = left ? x : y;
        return;
    }
    const float peak = max(x, y);
    const float u = precise::exp2(x - peak), v = precise::exp2(y - peak);
    const float total = u + v;
    out[i] = T(float(a[i]) * (u / total) + float(b[i]) * (v / total));
    if (i == row * uint(width)) state[row] = peak + precise::log2(total);
}

// FlashInfer DefaultAttention applies its ALiBi transform before capping.
// Its cap input scale includes sm_scale even with the bias enabled.
kernel void capped_bias(device float *scores, device const float *slope,
                        constant uint &rows, constant uint &keys,
                        constant uint &first, constant float &scale,
                        constant float &cap, constant float &pre,
                        uint i [[thread_position_in_grid]]) {
    uint row = i / keys;
    float delta = float(int(i % keys) - int(first + row % rows));
    float z = scores[i] * scale + slope[row / rows] * delta;
    scores[i] = cap * precise::tanh(z * pre);
}
