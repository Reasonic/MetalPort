#include <metal_stdlib>
using namespace metal;

kernel void scatter_atomic(device atomic_float *out, device const float *src,
        device const int *groups, constant int &width, constant int &rows,
        uint i [[thread_position_in_grid]]) {
    int dest=groups[i/width];
    if (dest>=0 && dest<rows)
        atomic_fetch_add_explicit(out+dest*width+i%width,src[i],memory_order_relaxed);
}

inline int lower_bound_group(device const int *ids,device const int *order,int n,int key) {
    int begin=0,end=n;
    while (begin<end) {
        int m=begin+(end-begin)/2;
        if (ids[order[m]]<key) begin=m+1;
        else end=m;
    }
    return begin;
}

// Stable index sorting and one writer per output element preserve source order.
kernel void scatter_ordered(device float *out, device const float *src,
        device const int *groups, device const int *order, constant int &width,
        constant int &n,constant int &mean,uint i [[thread_position_in_grid]]) {
    int dest=i/width;
    int begin=lower_bound_group(groups,order,n,dest);
    int end=lower_bound_group(groups,order,n,dest+1);
    float sum=out[i];
    for (int j=begin;j<end;j++) sum+=src[order[j]*width+i%width];
    out[i]=mean ? sum/max(1,end-begin) : sum;
}

// Keep the reduction order fixed on long runs while shortening serial sums.
kernel void scatter_grouped(device float *out, device const float *src,
        device const int *groups, device const int *order, constant int &width,
        constant int &n,constant int &mean,uint tid [[thread_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    uint i=tid/32;
    int dest=i/width;
    int begin=lower_bound_group(groups,order,n,dest);
    int end=lower_bound_group(groups,order,n,dest+1);
    float part=0.f;
    for (uint j=uint(begin)+lane;j<uint(end);j+=32) part+=src[order[j]*width+i%width];
    float sum=simd_sum(part);
    if (lane==0) {
        sum+=out[i];
        out[i]=mean ? sum/max(1,end-begin) : sum;
    }
}
