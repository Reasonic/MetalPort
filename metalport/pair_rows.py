"""Fuse checked FP32 pairwise FMA maps on two head groups."""
from functools import lru_cache
from inspect import Parameter,Signature
import math

import torch
from .runtime import Unsupported,check_inference,record


@lru_cache(maxsize=24)
def _kernel(dtype,left,right):
    scalar={torch.float32:'float',torch.float16:'half',torch.bfloat16:'bfloat'}[dtype]
    def output(slot,expr):
        a,c,b,d,neg=expr
        return f'{slot}=fma(x[{a}],p[{c}],{"-" if neg else ""}(x[{b}]*p[{d}]));'
    def branch(ptr,heads,head,origin,expr):
        return '\n'.join([
            f'uint j={origin}+2*((row*{heads}+{head})*width+column);',
            f'float2 x=float2({ptr}[j],{ptr}[j+1]);',
            'float r,s;',output('r',expr[0]),output('s',expr[1]),
            f'{ptr}[j]=T(r); {ptr}[j+1]=T(s);'])
    src=f'#define T {scalar}\n'+"""
#include <metal_stdlib>
using namespace metal;
kernel void run(device T *q, device T *k, device const float *table,
                constant uint &width, constant uint &h, constant uint &g,
                constant uint &length, constant float &scale,
                constant uint &q0, constant uint &k0, constant uint &t0,
                uint i [[thread_position_in_grid]]) {
    uint column=i%width, row=i/width/(h+g), head=i/width%(h+g);
    uint j=t0+2*((row%length)*width+column);
    float2 p=float2(table[j],table[j+1]*scale);
    if (head<h) {
""" +branch('q','h','head','q0',left)+'\n} else {\n'+branch('k','g','(head-h)','k0',right)+'\n}}'
    return torch.mps.compile_shader(src).run


class PairRows:
    def __init__(self,spec):
        names,self.left,self.right=spec
        self.signature=Signature(Parameter(k,Parameter.POSITIONAL_OR_KEYWORD) for k in names)

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            warps=kwargs.pop('num_warps',4)
            stages=kwargs.pop('num_stages',2)
            params=self.signature.bind(*args,**kwargs).arguments
            q,k,t,qr,kr,qh,kh,tr,n,b,scale,d,h,g,block=params.values()
            shape=grid(dict(params)) if callable(grid) else grid
            if (not isinstance(shape,tuple) or len(shape)!=2
                    or any(type(v) is not int or not 0<v<2**31 for v in (qr,kr,qh,kh,tr,n,b,d,h,g,block,warps,stages,*shape))
                    or shape!=(n*b,max(h,g)) or block>65536 or block&(block-1)
                    or warps not in (1,2,4,8,16,32) or stages>8 or type(scale) is not float
                    or not math.isfinite(scale) or abs(scale)>3.4e38 or n*b*d*(h+g)>=2**31):
                raise Unsupported("Invalid paired head grid, scale or tile")
            tensors=q,k,t
            if (not all(isinstance(x,torch.Tensor) and x.is_mps and x.layout==torch.strided
                        and x.device==q.device and x.is_contiguous() and not x.is_neg() and not x.is_conj()
                        and x.storage_offset()+x.numel()<2**31 for x in tensors)
                    or q.dtype not in (torch.float32,torch.float16,torch.bfloat16)
                    or k.dtype!=q.dtype or t.dtype!=torch.float32 or q.shape!=(b,n,h,2*d)
                    or k.shape!=(b,n,g,2*d) or t.shape!=(n,d,2)
                    or (qr,kr,qh,kh,tr)!=(q.stride(1),k.stride(1),q.stride(2),k.stride(2),t.stride(0))
                    or len({x.untyped_storage().data_ptr() for x in tensors})!=3):
                raise Unsupported("Expected independent contiguous head arrays and FP32 pairs")
            check_inference('triton.pairs',q)
            buffers=[x.as_strided((x.numel()+x.storage_offset(),),(1,),0) for x in tensors]
            kernel=_kernel(q.dtype,self.left,self.right)
            kernel(*buffers,d,h,g,n,scale,*(x.storage_offset() for x in tensors),threads=n*b*d*(h+g))
            record('triton.pairs/metal')
        return launch


@lru_cache(maxsize=1)
def _halves():
    return torch.mps.compile_shader("""
#include <metal_stdlib>
using namespace metal;
kernel void rotate(device const float *q, device const float *k,
                   device const float *cosine, device const float *sine,
                   device float *qo, device float *ko,
                   constant uint &h, constant uint &g, constant uint &width,
                   constant uint &period, uint i [[thread_position_in_grid]]) {
    uint row=i/width/(h+g), head=i/width%(h+g), col=i%width;
    bool left=head<h;
    uint j=left ? (row*h+head)*2*width+col : (row*g+head-h)*2*width+col;
    uint phase=(row%period)*2*width+col;
    float a=left ? q[j] : k[j], b=left ? q[j+width] : k[j+width];
    volatile float ac=a*cosine[phase], bs=b*sine[phase];
    volatile float bc=b*cosine[phase+width], asine=a*sine[phase+width];
    if (left) { qo[j]=ac-bs; qo[j+width]=bc+asine; }
    else { ko[j]=ac-bs; ko[j+width]=bc+asine; }
}
""").rotate


def rotate_halves(q,k,cos,sin):
    """Rotate FP32 [batch, heads, time, width] pairs with full-width phase tables."""
    if (not all(isinstance(t,torch.Tensor) and t.layout==torch.strided and t.is_mps
                and t.device==q.device and t.dtype==torch.float32 and not t.is_neg()
                for t in (q,k,cos,sin)) or q.ndim!=4 or k.ndim!=4):
        raise Unsupported("Expected MPS FP32 head arrays and phase tables")
    b,h,n,d=q.shape
    g=k.shape[1]
    if (min(b,h,g,n,d)<1 or d%2 or k.shape!=(b,g,n,d)
            or cos.shape not in ((1,n,d),(b,n,d)) or sin.shape!=cos.shape
            or b*(h+g)*n*d>=2**31):
        raise Unsupported("Incompatible rotary widths, batches or sequence lengths")
    check_inference('rotary.halves',q)
    from .spatial import _base
    a,c=_base(q.transpose(1,2)),_base(k.transpose(1,2))
    out_a,out_c=torch.empty_like(a),torch.empty_like(c)
    _halves()(a,c,_base(cos),_base(sin),out_a,out_c,h,g,d//2,cos.size(0)*n,
              threads=b*n*(h+g)*(d//2))
    record('rotary.halves/metal')
    return out_a.transpose(1,2),out_c.transpose(1,2)


@lru_cache(maxsize=16)
def _section_kernel(dtype,signs):
    scalar={torch.float32:'float',torch.float16:'half',torch.bfloat16:'bfloat'}[dtype]
    src="""#include <metal_stdlib>
using namespace metal;
kernel void apply_sections(device T *q, device T *k, device const float *cosine, device const float *sine,
                           constant uint &h, constant uint &g, constant uint &width, constant uint &rows,
                           constant uint &first, constant uint &second, constant uint &q0, constant uint &k0,
                           constant uint &c0, constant uint &s0, uint i [[thread_position_in_grid]]) {
    uint col=i%width, head=(i/width)%(h+g), row=(i/width)/(h+g);
    uint section=uint(col>=first)+uint(col>=second);
    uint phase=(section*rows+row)*2*width+col;
    float c=cosine[c0+phase], s=sine[s0+phase];
"""
    for i,(ptr,count,index) in enumerate([('q','h','head'),('k','g','(head-h)')]):
        src+='if(head<h){' if i==0 else 'else {'
        op,other=['-' if flag else '+' for flag in signs[i*2:i*2+2]]
        src+=f"""
    uint j={ptr}0+(row*{count}+{index})*2*width+col;
    float a=float({ptr}[j]), b=float({ptr}[j+width]);
    {ptr}[j]=T(a*c {op} b*s);
    {ptr}[j+width]=T(b*c {other} a*s);
}}
"""
    return torch.mps.compile_shader(f'#define T {scalar}\n'+src+'}').apply_sections


class SectionPairs:
    def __init__(self,spec):
        names,self.forward,self.inverse=spec
        self.signature=Signature(Parameter(name,Parameter.POSITIONAL_OR_KEYWORD,
                                 default=False if i==15 else Parameter.empty) for i,name in enumerate(names))

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            params=self.signature.bind(*args,**kwargs)
            params.apply_defaults()
            q,k,c,s,n,b,h,g,d,ph,pg,pd,first,extra,block,reverse=params.arguments.values()
            shape=grid(dict(params.arguments)) if callable(grid) else grid
            if (not isinstance(shape,tuple) or len(shape)!=1 or type(shape[0]) is not int
                    or any(type(i) is not int or not 0<i<2**31 for i in (n,b,h,g,d,ph,pg,pd,block))
                    or type(reverse) is not bool or shape!=(n*b,) or d%2 or block!=max(ph,pg)
                    or (ph,pg,pd)!=tuple(1<<(i-1).bit_length() for i in (h,g,d))
                    or type(first) is not int or type(extra) is not int
                    or not 0<=first<=first+extra<=d//2 or n*b*3*d>=2**31
                    or max(ph,pg)*pd>2**20 or n*b*(h+g)*d>=2**31):
                raise Unsupported("Expected valid sections, padded head widths and a complete token grid")
            tensors=q,k,c,s
            if (not all(isinstance(x,torch.Tensor) and x.is_mps and x.layout==torch.strided
                        and x.device==q.device and x.is_contiguous() and not x.is_neg()
                        and x.storage_offset()+x.numel()<2**31 for x in tensors)
                    or q.dtype not in (torch.float32,torch.float16,torch.bfloat16) or q.dtype!=k.dtype
                    or c.dtype!=torch.float32 or s.dtype!=c.dtype
                    or q.shape!=(b,n,h,d) or k.shape!=(b,n,g,d)
                    or c.shape!=(3,b,n,d) or s.shape!=c.shape
                    or len({x.untyped_storage().data_ptr() for x in tensors})!=4):
                raise Unsupported("Expected separate MPS heads and three contiguous FP32 phase tables")
            check_inference('triton.sections',q)
            buffers=[x.as_strided((x.numel()+x.storage_offset(),),(1,),0) for x in tensors]
            kernel=_section_kernel(q.dtype,self.inverse if reverse else self.forward)
            kernel(*buffers,h,g,d//2,n*b,first,first+extra,*(x.storage_offset() for x in tensors),
                   threads=b*n*(h+g)*(d//2))
            record('triton.sections/metal')
        return launch
