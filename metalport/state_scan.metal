#include <metal_stdlib>
using namespace metal;

// One SIMD group per feature. Each lane holds a subset of the recurrent state.
kernel void grouped_scan(device float *out, device float *last,
        device const float *x, device const float *dt, device const float *a,
        device const float *b, device const float *c, device const float *skip,
        device const float *initial, device const int *seq,
        constant int &length, constant int &heads, constant int &width,
        constant int &groups, constant int &states, constant int &reset,
        uint tid [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint row=tid/32, feature=row%(heads*width), head=feature/width;
    uint batch=row/(heads*width), group=head/(heads/groups);
#if PACKED
    // One independent SIMD group per (sequence, feature). Offsets have
    // already been checked against the concatenated token buffer.
    uint start=seq[batch], stop=seq[batch+1];
#else
    uint start=batch*length, stop=start+length;
#endif
    float mem[PARTS];
    for (int k=0;k<PARTS;k++) {
        uint s=32*k+lane;
        mem[k]=s<states ? initial[row*states+s] : 0.f;
    }
    for (uint token=start;token<stop;token++) {
        uint idx=token*heads*width+feature;
        uint offset=(token*groups+group)*states;
#if PACKED
        constexpr bool clear=false;
#else
        bool clear=reset && token>start && seq[token]!=seq[token-1];
#endif
        float step=dt[SHARED ? token*heads+head : idx];
        float decay=SHARED ? precise::exp(a[head]*step) : 0.f;
        float val=x[idx], sum=0.f;
        for (int k=0;k<PARTS;k++) {
            uint s=32*k+lane;
            if (s<states) {
                float factor=SHARED ? decay : precise::exp(a[feature*states+s]*step);
                mem[k]=fma(factor,clear ? 0.f : mem[k],(step*b[offset+s])*val);
                sum=fma(mem[k],c[offset+s],sum);
            }
        }
        float total=simd_sum(sum);
        if (lane==0) out[idx]=fma(val,skip[feature],total);
    }
    for (int k=0;k<PARTS;k++) {
        uint s=32*k+lane;
        if (s<states) last[row*states+s]=mem[k];
    }
}
