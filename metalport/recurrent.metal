#include <metal_stdlib>
using namespace metal;

// A thread owns one feature of a sequence and writes a separate final state.
// Sequence tensors are contiguous BTD and the recurrence stays in FP32.
kernel void gated_scan(device float *y, device float *last,
    device const float *x, device const float *delta, device const float *a,
    device const float *b, device const float *c, device const float *skip,
    device const float *gate, device const float *initial,
    constant int &length, constant int &width, uint row [[thread_position_in_grid]]) {
    uint d = row % width, batch = row / width;
    float h[STATES];
    for (int j=0; j<STATES; ++j) h[j] = initial[row*STATES+j];
    for (int t=0; t<length; ++t) {
        uint token = batch*length+t, idx = token*width+d;
        float v = delta[idx], e = precise::exp(-abs(v));
        float dt = max(v,0.f)+(e<0.005f ? e*(1.f-e*(0.5f-e/3.f)) : precise::log(1.f+e));
        float z = gate[idx], value = skip[d]*x[idx];
        for (int j=0; j<STATES; ++j) {
            uint k = token*STATES+j;
            h[j] = fma(precise::exp(a[d*STATES+j]*dt), h[j], dt*b[k]*x[idx]);
            value = fma(h[j],c[k],value);
        }
        y[idx] = value*(z/(1.f+precise::exp(-z)));
    }
    for (int j=0; j<STATES; ++j) last[row*STATES+j] = h[j];
}
