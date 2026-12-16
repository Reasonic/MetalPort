"""Avoid incorrect MPS constant padding on long 1D tensors in PyTorch 2.9.1."""
import torch
from .runtime import record


def _vector(input,pad,fill):
    if (not isinstance(input,torch.Tensor) or not input.is_mps or input.layout!=torch.strided
            or input.ndim!=1 or input.dtype not in (torch.float32,torch.float16,torch.bfloat16)
            or torch.is_grad_enabled() or not isinstance(pad,(tuple,list)) or len(pad)!=2
            or not all(type(n) is int for n in pad) or type(fill) not in (float,int)):
        return None
    left,right=pad
    start=max(-left,0)
    stop=input.size(0)-max(-right,0)
    if stop<start:
        raise RuntimeError("Constant padding would crop beyond the input vector")
    pieces=[input[start:stop]]
    if left>0:
        pieces.insert(0,input.new_full((left,),fill))
    if right>0:
        pieces.append(input.new_full((right,),fill))
    out=torch.cat(pieces) if len(pieces)>1 else pieces[0].clone()
    record('pad/constant_vector')
    return out


def pad(input,pad,mode='constant',value=None):
    if mode=='constant':
        result=_vector(input,pad,0. if value is None else value)
        if result is not None:
            return result
    return torch.nn.functional.pad(input,pad,mode,value)


def constant_pad_nd(input,pad,value=0):
    result=_vector(input,pad,value)
    if result is not None:
        return result
    return torch.constant_pad_nd(input,pad,value)
