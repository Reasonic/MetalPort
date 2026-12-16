#include <metal_stdlib>
using namespace metal;

// Each source sample deposits energy into up to four target pixels.
// Relaxed addition is enough: no thread reads the result during this dispatch.
kernel void splat(device atomic_float *out, device const float *src,
                  device const float *coords, constant int &c, constant int &h,
                  constant int &w, constant int &normalized,
                  uint index [[thread_position_in_grid]]) {
    const int area = h*w;
    const int plane = int(index)/area;
    const int sample = int(index)%area;
    const int batch = plane/c;
    float x, y;
    if (normalized) {
        int i = 2*(batch*area + sample);
        x = ((coords[i]+1.0f)*w-1.0f)*0.5f;
        y = ((coords[i+1]+1.0f)*h-1.0f)*0.5f;
    } else {
        int i = batch*2*area + sample;
        x = sample%w + coords[i];
        y = sample/w + coords[i+area];
    }
    // Check IEEE exponent bits even under fast-math.
    if ((as_type<uint>(x)&0x7f800000u)==0x7f800000u ||
        (as_type<uint>(y)&0x7f800000u)==0x7f800000u ||
        x <= -1 || y <= -1 || x >= w || y >= h) return;
    int left = int(floor(x)), top = int(floor(y));
    float dx = x-left, dy = y-top;
    float value = src[index];
    for (int j = 0; j < 2; ++j) {
        int row = top+j;
        if (row < 0 || row >= h) continue;
        for (int i = 0; i < 2; ++i) {
            int col = left+i;
            if (col < 0 || col >= w) continue;
            float weight = (j ? dy : 1-dy) * (i ? dx : 1-dx);
            atomic_fetch_add_explicit(out+plane*area+row*w+col, value*weight, memory_order_relaxed);
        }
    }
}
