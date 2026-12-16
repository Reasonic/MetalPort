"""Direct Diffusers GGUF weight reads in transformed inference code."""
from functools import lru_cache
from pathlib import Path
import sys

import torch

from .runtime import Unsupported,record
from .spatial import _base


@lru_cache(maxsize=1)
def _kernel():
    return torch.mps.compile_shader(Path(__file__).with_suffix('.metal').read_text()).unpack_k


def unpack(data,kind):
    stride={'Q4_K':144,'Q5_K':176}.get(kind)
    if (stride is None or type(data) is not torch.Tensor or not data.is_mps
            or data.dtype!=torch.uint8 or data.layout!=torch.strided or data.ndim<1
            or not data.is_contiguous() or data.is_neg() or not data.numel()
            or data.size(-1)%stride or data.numel()//stride*256>=2**31):
        raise Unsupported("Expected complete contiguous Q4_K or Q5_K byte rows on MPS")
    result=torch.empty((*data.shape[:-1],data.size(-1)//stride*256),
                       device=data.device,dtype=torch.float16)
    _kernel()(result,_base(data),stride,threads=result.numel())
    record('gguf/'+kind)
    return result


def adapter(fn):
    utils=sys.modules.get('diffusers.quantizers.gguf.utils')
    if (utils is None or fn is not getattr(utils,'dequantize_gguf_tensor',None)
            or getattr(sys.modules.get('diffusers'),'__version__',None) not in ('0.35.2','0.37.1')):
        return fn

    def dequantize(tensor):
        if type(tensor) is utils.GGUFParameter and tensor.is_mps:
            kind=getattr(tensor.quant_type,'name',None)
            if kind in ('Q4_K','Q5_K'):
                return unpack(tensor.as_tensor(),kind)
        return fn(tensor)
    return dequantize
