#include <metal_stdlib>
using namespace metal;

kernel void normalize(device T *output, device float *stats,
                      device const T *input, device const T *weight,
                      constant uint &cols, constant float &eps,
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const uint base = row * cols;
    float squares = 0.0f;
    for (uint c=tid;c<cols;c+=128) {
        float v=float(input[base+c]);
        squares+=v*v;
    }
    threadgroup float partial[4];
    uint lane=tid%32;
    float sum=simd_sum(squares);
    if (lane==0) partial[tid/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=simd_sum(lane<4 ? partial[lane] : 0.0f);
    float inv=1.0f/precise::sqrt(total/float(cols)+eps);
    if (tid==0) stats[row]=inv;
    for (uint c=tid;c<cols;c+=128) {
        float scaled=float(input[base+c])*inv;
#if USE_OFFSET
        output[base+c]=T(scaled*(1.0f+float(weight[c])));
#else
        volatile T rounded=T(scaled);
        output[base+c]=T(float(rounded)*float(weight[c]));
#endif
    }
}
