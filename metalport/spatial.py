"""Fast inference primitives for NCHW models."""
from functools import lru_cache
import math
from pathlib import Path
import torch
from .runtime import Unsupported, dispatch, Adapter


def _base(x):
    if x.storage_offset():
        return x.clone(memory_format=torch.contiguous_format)
    return x.contiguous()


@lru_cache(maxsize=2)
def _shader(dtype):
    typ = "float" if dtype == torch.float32 else "half"
    return torch.mps.compile_shader(f"#define TYPE {typ}\n"+Path(__file__).with_suffix(".metal").read_text())


def _check(x):
    if (x.ndim != 4 or min(x.shape)<1 or x.device.type != "mps" or x.numel()>=2**31
            or x.dtype not in (torch.float32, torch.float16)):
        raise Unsupported("Expected nonempty FP16 or FP32 NCHW on MPS within int32 indexing")


def _warp(x, flow, border):
    n,c,h,w = x.shape
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _shader(x.dtype).warp_pixels(out,_base(x),_base(flow),h,w,c,int(border),
                                 threads=n*((c+7)//8)*h*w)
    return out


def flow_warp(x, flow, padding="zeros"):
    """Bilinear warp by FP32 pixel displacements [N,2,H,W]. Finite inputs only."""
    _check(x)
    n,c,h,w = x.shape
    if (padding not in ("border","zeros") or flow.shape != (n,2,h,w)
            or flow.dtype != torch.float32 or flow.device != x.device or flow.numel()>=2**31):
        raise Unsupported("Expected same-device FP32 xy flow and zeros or border padding")
    return dispatch("flow_warp", Adapter("metal", _warp), x, flow, padding=="border")


def _shuffle(x, scale, slope):
    n,c,h,w = x.shape
    out = x.new_empty((n,c//(scale*scale),h*scale,w*scale))
    _shader(x.dtype).shuffle_act(out,_base(x),h,w,scale,float(slope),threads=out.numel()//(scale*scale))
    return out


def shuffle_activation(x, scale, negative_slope=0.):
    """Pixel shuffle with a fused ReLU or leaky ReLU."""
    _check(x)
    n,c,h,w = x.shape
    if type(scale) is not int or not 1<=scale<=8 or c%(scale*scale) or not math.isfinite(negative_slope):
        raise ValueError("Invalid scale, channel count or slope")
    return dispatch("shuffle_activation",Adapter("metal",_shuffle),x,scale,negative_slope,
                    output_shape=(n,c//(scale*scale),h*scale,w*scale))
