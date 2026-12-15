#include <metal_stdlib>
using namespace metal;

// One threadgroup per token, eight SIMD groups on Apple GPUs.
kernel void norm_rope(device T* result, device const T* input, device const T* weight,
                      device const float* cosine, device const float* sine,
                      constant int& tokens, constant int& width, constant int& head,
                      constant float& eps, uint row [[threadgroup_position_in_grid]],
                      uint i [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    int start = int(row) * width;
    float squares = 0;
    for (int c=i; c<width; c+=256) {
        float x = float(input[start+c]);
        squares = fma(x,x,squares);
    }
    float sum = simd_sum(squares);
    if (i%32==0) partial[i/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(i%32<8 ? partial[i%32] : 0.f);
    float scale = rsqrt(total/float(width)+eps);
    for (int c=i*2; c<width; c+=512) {
        int f = (row%tokens)*head+c%head;
        float a = float(T(float(input[start+c])*scale*float(weight[c])));
        float b = float(T(float(input[start+c+1])*scale*float(weight[c+1])));
        result[start+c] = T(a*cosine[f]-b*sine[f+1]);
        result[start+c+1] = T(b*cosine[f]+a*sine[f+1]);
    }
}
