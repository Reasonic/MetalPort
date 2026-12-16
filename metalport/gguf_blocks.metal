#include <metal_stdlib>
using namespace metal;

// 256 values per GGML super-block, eight subgroups of 32. Use byte
// addressing for the packed scale/min fields and optional fifth bit.
kernel void unpack_k(device half *dst, device const uchar *src,
                     constant uint &stride, uint i [[thread_position_in_grid]]) {
    device const uchar *p = src + (i >> 8) * stride;
    uint group = (i >> 5) & 7, lane = i & 31, j = group & 3;
    uint a = p[4+j], b = p[8+j], c = p[12+j];
    uint scale = group<4 ? (a&63) : ((c&15)|((a>>6)<<4));
    uint offset = group<4 ? (b&63) : ((c>>4)|((b>>6)<<4));
    uint shift = (group&1)*4;
    uint bits = (p[stride-128+(group>>1)*32+lane]>>shift)&15;
    if (stride==176) bits |= ((p[16+lane]>>group)&1)<<4;
    // Diffusers 0.35.2 uses FP16 intermediate tensors. Preserve every
    // rounding boundary, including the multiplication before subtraction.
    half d = as_type<half>(ushort(p[0]|(uint(p[1])<<8)));
    half m = as_type<half>(ushort(p[2]|(uint(p[3])<<8)));
    volatile half ds = d * half(scale);
    volatile half dm = m * half(offset);
    volatile half value = ds * half(bits);
    dst[i] = value - dm;
}
