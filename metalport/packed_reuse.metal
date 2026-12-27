#include <metal_stdlib>
using namespace metal;
#define HEIGHT 2

inline float4 unpack_codes(uchar4 packed, float scale) {
    uint4 bits=uint4(packed);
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
    return as_type<float4>(decoded|sign)*scale;
}

// Each lane keeps one accumulator per (token, output row) in registers.
// Each vector of activations and each weight code is read once per tile.
kernel void project(device const float4 *x, device const uchar4 *w,
                    device const float *scale, device float *out,
                    constant uint &rows, constant uint &tiles, constant uint &tokens,
                    uint tid [[thread_position_in_grid]]) {
    // Even row pairs never straddle a 128-row scale block. For a tail,
    // duplicate the final valid input and suppress stores for the padding.
    uint first=(tid/32)*HEIGHT, lane=tid%32;
    uint row=first%rows, batch=(first/rows)*REUSE;
    float4 sums[HEIGHT][REUSE] = {};
    for(uint tile=0; tile<tiles; ++tile) {
        float4 activation[REUSE];
        #pragma unroll
        for (uint j=0; j<REUSE; ++j)
            activation[j]=x[((min(batch+j,tokens-1)*tiles+tile)*32)+lane];
        #pragma unroll
        for (uint i=0; i<HEIGHT; ++i) {
            float4 weight=unpack_codes(w[((row+i)*tiles+tile)*32+lane],
                                       scale[(row/128)*tiles+tile]);
            #pragma unroll
            for (uint j=0; j<REUSE; ++j)
                sums[i][j]=fma(weight,activation[j],sums[i][j]);
        }
    }
    #pragma unroll
    for (uint i=0; i<HEIGHT; ++i) {
        #pragma unroll
        for (uint j=0; j<REUSE; ++j) {
            float4 a=sums[i][j];
            float sum=simd_sum((a.x+a.y)+(a.z+a.w));
            if(!lane && batch+j<tokens) out[(batch+j)*rows+row+i]=sum;
        }
    }
}
