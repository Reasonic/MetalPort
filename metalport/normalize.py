"""Last-axis L2 normalization for inference on Apple GPUs."""
from functools import lru_cache
import math
from pathlib import Path
import torch
from .runtime import Adapter, Unsupported, dispatch
from .spatial import _base


@lru_cache(maxsize=1)
def _lib():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


def _unit(x,eps):
    out = torch.empty_like(x,memory_format=torch.contiguous_format)
    width = x.shape[-1]
    _lib().unit_rows(out,_base(x),width,float(eps),threads=x.numel()//width*32,group_size=32)
    return out


def unit_norm(x,eps=1e-12):
    """FP32 last-axis x/max(norm(x),eps). Use zero epsilon only on nonzero rows."""
    if (x.ndim<1 or x.dtype!=torch.float32 or x.device.type!="mps"
            or not 1<=x.numel()<2**31 or x.shape[-1]>65536
            or x.numel()//x.shape[-1]*32>=2**32 or eps<0 or not math.isfinite(eps)):
        raise Unsupported("Expected finite nonnegative epsilon and nonempty FP32 MPS vectors")
    return dispatch("unit_norm",Adapter("metal",_unit),x,eps)
