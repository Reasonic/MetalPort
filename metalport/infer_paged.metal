#include <metal_stdlib>
using namespace metal;

// One 128-thread group per request and query head. The CSR index is
// validated once at plan time. Keys and values stay in physical page order.
kernel void batch_read(device const T *query, device const T *keys, device const T *values,
        device T *out, device float *lse, device const int *pages, device const int *requests,
        constant uint &ko, constant uint &vo, constant uint &planes, constant uint &heads,
        constant uint &groups, constant uint &width, constant uint &size, constant uint &hnd,
        constant uint &window, constant float &scale, constant float &cap,
        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float score[4096];
    threadgroup float scratch[4];
    uint batch=row/heads, group=(row%heads)/(heads/groups);
    uint offset=uint(requests[batch*2]), length=uint(requests[batch*2+1]);
    uint count=min(length,window), start=length-count;
    uint vec=lane%32, simd=lane/32;
    for (uint t=simd;t<count;t+=4) {
        uint pos=start+t;
        uint page=uint(pages[offset+pos/size]);
        uint idx=hnd ? group*size+pos%size : (pos%size)*groups+group;
        uint base=ko+(page*planes*size*groups+idx)*width;
        float dot=0.f;
        for (uint j=vec;j<width;j+=32)
            dot=fma(float(query[row*width+j]),float(keys[base+j]),dot);
        float z=simd_sum(dot)*scale;
        if (vec==0) score[t]=cap>0.f ? cap*precise::tanh(z/cap) : z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float high=-INFINITY;
    for(uint t=lane;t<count;t+=128) high=max(high,score[t]);
    high=simd_max(high);
    if(vec==0) scratch[simd]=high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    high=simd_max(vec<4 ? scratch[vec] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=0.f;
    for(uint t=lane;t<count;t+=128) {
        float weight=precise::exp(score[t]-high);
        score[t]=weight;
        total+=weight;
    }
    total=simd_sum(total);
    if(vec==0) scratch[simd]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total=simd_sum(vec<4 ? scratch[vec] : 0.f);
    if(lane==0) lse[row]=(high+precise::log(total))*1.4426950408889634f;
    for(uint j=lane;j<width;j+=128) {
        float acc=0.f;
        for(uint t=0;t<count;) {
            uint pos=start+t;
            uint page=uint(pages[offset+pos/size]);
            uint idx=hnd ? group*size+pos%size : (pos%size)*groups+group;
            uint base=vo+(page*planes*size*groups+idx)*width+j;
            uint step=hnd ? width : groups*width;
            uint stop=min(count-t,size-pos%size);
            for(uint r=0;r<stop;r++) acc=fma(score[t+r],float(values[base+r*step]),acc);
            t+=stop;
        }
        out[row*width+j]=T(acc/total);
    }
}
