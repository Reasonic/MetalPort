#include <metal_stdlib>
using namespace metal;

// One independent horizontal lookup per pixel, with zero outside the row.
kernel void linear_correlation(device float *out, device const float *volume,
                               device const float *coords, constant int &area,
                               constant int &channels, constant int &depth,
                               constant int &radius, uint id [[thread_position_in_grid]]) {
    int pixel = int(id) % area;
    int batch = int(id) / area;
    int taps = 2 * radius + 1;
    float position = coords[batch * channels * area + pixel];
    bool finite = (as_type<uint>(position) & 0x7f800000u) != 0x7f800000u;
    float lower = finite ? floor(position) : 0.0f;
    int first = int(clamp(lower, -float(radius+2), float(depth+radius+1))) - radius;
    float fraction = position - lower;
    device const float *line = volume + int(id) * depth;
    float left = uint(first) < uint(depth) ? line[first] : 0.0f;
    for (int i = 0; i < taps; ++i) {
        int j = first + i + 1;
        float right = uint(j) < uint(depth) ? line[j] : 0.0f;
        // Preserve both FP32 products. Contracting a multiply into the add
        // changes recurrent disparity estimates after repeated updates.
        volatile float a = left * (1.0f - fraction);
        volatile float b = right * fraction;
        out[(batch * taps + i) * area + pixel] = finite ?
            a + b : as_type<float>(0x7fc00000u);
        left = right;
    }
}
