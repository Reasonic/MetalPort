"""Flow-guided DCNv2. Stride and dilation one, same padding, dense convolution."""
from functools import lru_cache
import math
from pathlib import Path
import torch
from .spatial import _base, _check
from .runtime import Adapter, Unsupported, dispatch


@lru_cache(maxsize=32)
def _shader(count, channels, groups, kh, kw, source, pred, col):
    types = {torch.float16:"half", torch.float32:"float"}
    params = dict(CHANNELS_PER_INPUT=channels, GROUPS_PER_INPUT=groups//count,
                  WIDTH=count*channels//groups, KH=kh, KW=kw, POINTS=kh*kw,
                  TAPS=kh*kw*groups,SRC=types[source],PRED=types[pred],COL=types[col])
    header = "".join(f"#define {key} {value}\n" for key,value in params.items())
    return torch.mps.compile_shader(header+Path(__file__).with_suffix(".metal").read_text())


def _guided(first, second, flows, pred, weight, bias, limit, groups):
    n,c,h,w = first.shape
    co,ci,kh,kw = weight.shape
    features = ci*kh*kw
    columns = weight.new_empty((n,features,h*w))
    lib = _shader(len(flows),c,groups,kh,kw,first.dtype,pred.dtype,weight.dtype)
    a,fa = _base(first),_base(flows[0])
    b,fb = (a,fa) if second is None else (_base(second),_base(flows[1]))
    lib.sample_columns(columns,a,b,fa,fb,_base(pred),h,w,float(limit),threads=n*groups*kh*kw*h*w)
    flat = weight.reshape(co,features)
    out = flat @ (columns[0] if n==1 else columns)
    out = out.reshape(n,co,h,w).to(first.dtype)
    if bias is not None:
        out = out + bias.to(first.dtype).view(1,co,1,1)
    return out


def guided_deform(sources, flows, prediction, weight, bias=None, *, limit, deform_groups):
    """Align one or two equal-sized NCHW tensors with one FP32 xy flow per tensor.

    Packed [N,3*G*kH*kW,H,W] prediction stores (dy,dx) pairs then mask logits.
    Apply limit*tanh to residuals and sigmoid to mask. Weight dtype selects
    column and matmul precision. Output and bias addition use the source dtype.
    """
    count = len(sources)
    if count not in (1,2) or len(flows)!=count:
        raise Unsupported("Expected one or two sources, each with one flow")
    x = sources[0]
    for t in (*sources, prediction, weight):
        _check(t)
    n,c,h,w = x.shape
    co,ci,kh,kw = weight.shape
    g = deform_groups
    if (type(g) is not int or g<=0 or g%count or ci!=count*c or ci%g or not (kh%2 and kw%2)
            or any(t.device!=x.device or t.shape!=x.shape or t.dtype!=x.dtype for t in sources)
            or any(t.shape!=(n,2,h,w) or t.dtype!=torch.float32 or t.device!=x.device for t in flows)
            or prediction.shape!=(n,3*g*kh*kw,h,w) or prediction.device!=x.device
            or weight.device!=x.device or not math.isfinite(limit) or limit<0
            or (bias is not None and (bias.shape!=(co,) or bias.device!=x.device
                                     or bias.dtype not in (torch.float32,torch.float16)))
            or n*max(ci*kh*kw,co)*h*w>=2**31):
        raise Unsupported("Invalid guided deformation layout, dtype, device or index range")
    return dispatch("guided_deform", Adapter("metal",_guided),x,sources[1] if count==2 else None,
                    flows,prediction,weight,bias,limit,g,output_shape=(n,co,h,w))
