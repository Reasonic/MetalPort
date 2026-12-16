#include <metal_stdlib>
using namespace metal;

// Each SIMD group computes one FP32 output. One lane consumes four
// consecutive codes per scale tile. The loader excludes NaN and infinity.
kernel void project(device const float4 *x, device const uchar4 *w,
                    device const float *scale, device float *out,
                    constant uint &rows, constant uint &tiles,
                    uint tid [[thread_position_in_grid]]) {
    uint index=tid/32, lane=tid%32;
    uint row=index%rows, batch=index/rows;
    uint xp=batch*tiles*32+lane, wp=row*tiles*32+lane;
    float4 acc=0.f;
    for(uint tile=0;tile<tiles;++tile) {
        uint4 bits=uint4(w[wp+32*tile]);
        uint4 mag=bits&127u, sign=(bits&128u)<<24;
#if E5
        uint4 normal=(mag+448u)<<21;
        uint4 sub=as_type<uint4>(float4(mag)*0x1p-16f);
        uint4 decoded=select(sub,normal,mag>=4u);
#else
        uint4 normal=(mag+960u)<<20;
        uint4 sub=as_type<uint4>(float4(mag)*0x1p-9f);
        uint4 decoded=select(sub,normal,mag>=8u);
#endif
        float4 value=as_type<float4>(decoded|sign)*scale[(row/128)*tiles+tile];
        acc=fma(value,x[xp+32*tile],acc);
    }
    float sum=simd_sum((acc.x+acc.y)+(acc.z+acc.w));
    if(!lane) out[index]=sum;
}
