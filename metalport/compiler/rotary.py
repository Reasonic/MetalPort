"""One Metal dispatch for FP32 query and append-key rotations over ragged prefixes."""
from functools import lru_cache

import torch

from ..runtime import record
from ..spatial import _base
from .ir import require


@lru_cache(maxsize=6)
def _library(dtype,trig):
    types={torch.float16:'half',torch.float32:'float',torch.bfloat16:'bfloat'}
    header=f'#define T {types[dtype]}\n#define C {types[trig]}\n'
    return torch.mps.compile_shader(header+"""
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
kernel void rotate_pair(device const T *q,device const T *k,
                        device const C *cosine,device const C *sine,
                        device const int *start,device T *oq,device T *ok,
                        constant uint &nq,constant uint &nk,constant uint &hq,
                        constant uint &hk,constant uint &d,constant uint &half_rot,
                        constant uint &interleave,constant uint &advance,
                        uint i [[thread_position_in_grid]]) {
    uint qr=nq*hq, rows=qr+nk*hk, row=i/d, j=i%d;
    uint b=row/rows, t=row%rows;
    bool query=t<qr;
    uint r=query ? t : t-qr;
    uint base=(b*(query ? qr : nk*hk)+r)*d;
    device const T *src=(query ? q:k)+base;
    device T *dst=(query ? oq:ok)+base;
    if(j>=2*half_rot){dst[j]=src[j];return;}
    if(j>=half_rot) return;
    uint pos=uint(start[b])+(query ? (advance ? r/hq:0u) : r/hk);
    uint a=interleave ? 2*j : j, z=interleave ? a+1 : a+half_rot;
    float x=float(src[a]), y=float(src[z]);
    float c=float(cosine[pos*half_rot+j]), s=float(sine[pos*half_rot+j]);
    dst[a]=T(x*c-y*s);
    dst[z]=T(x*s+y*c);
}
""").rotate_pair


def rotate(q,k,cos,sin,sizes,interleaved,advance):
    # Input shapes and positions are checked by cache_pages.rotate.
    require(q.ndim==k.ndim==4 and q.size(3)==k.size(3) and q.dtype==k.dtype and q.is_mps
            and q.device==k.device==cos.device==sin.device and cos.ndim==2 and cos.shape==sin.shape
            and cos.dtype==sin.dtype and 0<2*cos.size(1)<=q.size(3)
            and min(*q.shape,*k.shape)>0,'Incompatible rotary operands')
    require(len(sizes)==len(q)==len(k) and all(type(n) is int and 0<=n<2**31 for n in sizes))
    require(all(not t.requires_grad and not t.is_conj() and not t.is_neg() and t.layout==torch.strided
                for t in (q,k,cos,sin)) and 0<q.numel()+k.numel()<2**31 and cos.numel()<2**31)
    require(max(sizes)+max(k.size(1),q.size(1) if advance else 1)<=len(cos))
    starts=torch.tensor(sizes,device=q.device,dtype=torch.int32)
    out,new=(torch.empty_like(t,memory_format=torch.contiguous_format) for t in (q,k))
    _library(q.dtype,cos.dtype)(_base(q),_base(k),_base(cos),_base(sin),starts,out,new,
                                q.size(1),k.size(1),q.size(2),k.size(2),q.size(3),cos.size(1),
                                int(interleaved),int(advance),threads=q.numel()+k.numel())
    record('compiler/rotary_pair')
    return out,new
