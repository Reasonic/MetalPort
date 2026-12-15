#include <metal_stdlib>
using namespace metal;

// One SIMD group per vector, with every lane participating in the reduction.
kernel void unit_rows(device float* y, device const float* x, constant int& width,
                      constant float& eps, uint tid [[thread_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    int base = int(tid/32)*width;
    float acc = 0.f;
    for (int i=lane; i<width; i+=32) {
        float v=x[base+i];
        acc=fma(v,v,acc);
    }
    float norm=max(precise::sqrt(simd_sum(acc)),eps);
    for (int i=lane; i<width; i+=32) y[base+i]=x[base+i]/norm;
}
