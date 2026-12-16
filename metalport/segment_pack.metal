#include <metal_stdlib>
using namespace metal;

// One thread per output byte. Upper bound skips empty segments with
// repeated byte offsets. No input from the next request can enter the tail.
kernel void pack_segments(device const uchar *x, device const int *edges,
        device const int *bytes, device uchar *out, constant uint &count,
        constant uint &little, uint i [[thread_position_in_grid]]) {
    uint lo=0, hi=count;
    while (lo+1<hi) {
        uint mid=(lo+hi)/2;
        if (uint(bytes[mid])<=i) lo=mid;
        else hi=mid;
    }
    uint start=uint(edges[lo])+8*(i-uint(bytes[lo]));
    uint stop=min(8u,uint(edges[lo+1])-start);
    uint value=0;
    for (uint j=0;j<stop;j++)
        if (x[start+j]) value|=1u<<(little ? j : 7-j);
    out[i]=uchar(value);
}
