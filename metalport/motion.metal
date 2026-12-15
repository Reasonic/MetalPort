#include <metal_stdlib>
using namespace metal;

// NCHW, one thread per output element. Adjacent threads usually read the
// same feature channel and displacement at consecutive spatial locations.
kernel void correlation_nchw(
    device float* out, device const float* a, device const float* b,
    constant int& channels, constant int& height, constant int& width,
    constant int& radius, constant int& stride, constant int& dilation,
    uint tid [[thread_position_in_grid]]) {
    const int ow = 1 + (width - 1) / stride;
    const int oh = 1 + (height - 1) / stride;
    const int win = 2 * radius + 1;
    const int x = (int(tid) % ow) * stride;
    const int y = ((int(tid) / ow) % oh) * stride;
    const int plane = int(tid) / (ow * oh);
    const int batch = plane / (win * win);
    const int bx = x + (plane % win - radius) * dilation;
    const int by = y + ((plane / win) % win - radius) * dilation;
    if (bx < 0 || by < 0 || bx >= width || by >= height) {
        out[tid] = 0.0f;
        return;
    }
    const int area = height * width;
    const int start = batch * channels * area;
    float sum = 0.0f;
    for (int c = 0; c < channels; ++c) {
        const int base = start + c * area;
        sum = fma(a[base + y * width + x], b[base + by * width + bx], sum);
    }
    out[tid] = sum / float(channels);
}

// Each pixel owns a distinct rank-one filter. Keep both reductions local,
// without materializing an N*C*H*W*Kh*Kw product or a padded window tensor.
kernel void separable_nchw(
    device float* out, device const float* img, device const float* vert,
    device const float* hor, constant int& channels, constant int& height,
    constant int& width, constant int& kh, constant int& kw,
    uint tid [[thread_position_in_grid]]) {
    const int area = height * width;
    const int pixel = int(tid) % area;
    const int plane = int(tid) / area;
    const int batch = plane / channels;
    const int iw = width + (kw - 1);
    const int base = (plane * (height + (kh - 1)) + pixel / width) * iw + pixel % width;
    const int v0 = batch * kh * area + pixel;
    const int h0 = batch * kw * area + pixel;
    float sum = 0.0f;
    for (int j = 0; j < kh; ++j) {
        float row = 0.0f;
        for (int i = 0; i < kw; ++i) {
            row = fma(img[base + j * iw + i], hor[h0 + i * area], row);
        }
        sum = fma(row, vert[v0 + j * area], sum);
    }
    out[tid] = sum;
}
