"""Spatial packing and summation for four-direction sequence models."""
from functools import lru_cache
from pathlib import Path
import torch
from .runtime import Adapter, dispatch, Unsupported
from .spatial import _base, _check


@lru_cache(maxsize=1)
def _lib():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


def _pack(x):
    n,c,h,w = x.shape
    y = x.new_empty((n,4,c,h*w))
    _lib().expand4(y,_base(x),h,w,c,threads=x.numel())
    return y


def _merge(x,h,w):
    n,_,c,size = x.shape
    y = x.new_empty((n,c,size))
    _lib().merge4(y,_base(x),h,w,c,threads=y.numel())
    return y


def pack_directions(x):
    """FP32 [N,C,H,W] to [N,4,C,H*W] in row, column and reversed orders."""
    _check(x)
    if x.dtype!=torch.float32 or 4*x.numel()>=2**31:
        raise Unsupported("Expected FP32 input and int32 packed indices")
    n,c,h,w = x.shape
    return dispatch("pack_directions",Adapter("metal",_pack),x,output_shape=(n,4,c,h*w))


def sum_directions(x,h,w):
    """Undo each order and sum, returning [N,C,H*W]."""
    _check(x)
    n,k,c,size = x.shape
    if (x.dtype!=torch.float32 or k!=4 or type(h)!=int or type(w)!=int
            or min(h,w)<1 or h*w!=size):
        raise Unsupported("Expected FP32 [N,4,C,H*W]")
    return dispatch("sum_directions",Adapter("metal",_merge),x,h,w,output_shape=(n,c,size))
