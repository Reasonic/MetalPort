"""Lossless compact storage experiments with escape reads from the source matrix."""

from functools import lru_cache
import torch
from sweep import HEADER, save

CODE = """
// Four codes share a word of high bits. Exponents outside the window
// mark that vector for an exact load of its four original FP32 values.
kernel void pack(device const ushort4 *w, device uchar4 *lo,
                 device ushort *hi, uint i [[thread_position_in_grid]]){
    uint4 bits=uint4(w[i]);
    uint4 exponent=(bits>>7)&255;
    uint4 e=exponent-BASE;
    uint4 val=(bits&127)|((bits>>8)&128);
    lo[i]=uchar4(val);
    uint enc=e.x|(e.y<<4)|(e.z<<8)|(e.w<<12);
    hi[i]=ushort(any(e>15) ? 65535u : enc);
}
kernel void project(device const uchar4 *lo,device const ushort *hi,device const float4 *src,
                    device const float4 *x,device float *y,constant uint& width,
                    uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint row=tid/32;
    float sum=0;
    #pragma clang loop unroll_count(UNROLL)
    for(uint i=lane;i<width;i+=32){
        uint j=row*width+i;
        uint packed=hi[j];
        uint4 e=((uint4(packed)>>uint4(0,4,8,12))&15u)+BASE;
        uint4 bits=uint4(lo[j]);
        float4 w=as_type<float4>(((bits & 128u)<<24)|(e<<23)|((bits&127u)<<16));
        if(packed==65535u)w=src[j];
        sum+=dot(w,x[i]);
    }
    float value=simd_sum(sum);
    if(lane==0)y[row]=value;
}
"""


@lru_cache(None)
def get(base, u):
    return torch.mps.compile_shader(
        HEADER + f"#define BASE {base}u\n#define UNROLL {u}\n" + CODE
    )


def experiments(w, x):
    m, k = w.shape
    src = w.float()
    lo = torch.empty_like(w, dtype=torch.uint8)
    hi = torch.empty(m, k // 4, device="mps", dtype=torch.int16)
    for base, u in ((111, 1), (111, 4), (112, 4), (110, 4), (111, 8)):
        lib = get(base, u)
        lib.pack(w, lo, hi, threads=m * k // 4, group_size=128)

        def launch():
            y = x.new_empty(m)
            lib.project(lo, hi, src, x, y, k // 4, threads=m * 32, group_size=128)
            return y

        yield f"compact_{base}_{u}", launch


if __name__ == "__main__":
    save(experiments)
