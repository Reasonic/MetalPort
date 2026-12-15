"""State-carrying scan and causal depthwise convolution for serial inference."""
from functools import lru_cache
from pathlib import Path
import torch
from torch.nn import functional as F
from .runtime import Unsupported


@lru_cache(maxsize=8)
def _kernel(size):
    return torch.mps.compile_shader(f"#define STATES {size}\n"+Path(__file__).with_suffix(".metal").read_text())


def gated_scan(x, delta, a, b, c, skip, gate, initial=None):
    """BTD input with already biased step logits, DS dynamics, BTS shared B and C."""
    if x.ndim != 3 or a.ndim != 2 or torch.is_grad_enabled():
        raise Unsupported("Expected BTD, DS and inference mode")
    n,t,d = x.shape
    s = a.shape[1]
    if initial is None:
        initial = x.new_zeros(n,d,s)
    args = (x,delta,a,b,c,skip,gate,initial)
    if (min(n,t,d,s)<1 or s>32 or delta.shape!=x.shape or gate.shape!=x.shape or
            a.shape!=(d,s) or b.shape!=(n,t,s) or c.shape!=b.shape or skip.shape!=(d,)
            or initial.shape!=(n,d,s) or x.device.type not in ("cpu","mps")
            or any(v.dtype!=torch.float32 or v.device!=x.device or v.numel()>=2**31 for v in args)):
        raise Unsupported("Expected compatible FP32 tensors and 1–32 states")
    if x.device.type=="cpu":
        state = initial
        out = []
        for i in range(t):
            dt = F.softplus(delta[:,i]).unsqueeze(-1)
            state = (a*dt).exp()*state+dt*b[:,i,None,:]*x[:,i,:,None]
            out.append((state*c[:,i,None,:]).sum(-1)+skip*x[:,i])
        return torch.stack(out,dim=1)*F.silu(gate),state
    y = x.new_empty(x.shape)
    last = initial.new_empty(initial.shape)
    # Storage offsets matter when projections are split into views.
    inp = [v.contiguous() if v.storage_offset()==0 else v.clone(memory_format=torch.contiguous_format) for v in args]
    _kernel(s).gated_scan(y,last,*inp,t,d,threads=n*d)
    return y,last


def causal_depthwise(x, weight, bias=None, history=None):
    """Apply a stride-one depthwise convolution to BTD and return K-1 recent samples."""
    if (x.ndim!=3 or weight.ndim!=3 or weight.shape[:2]!=(x.shape[-1],1)
            or min(*x.shape,weight.shape[-1])<1):
        raise Unsupported("Expected BTD and D1K")
    k = weight.shape[-1]-1
    seq = x.transpose(1,2)
    if history is not None:
        if history.shape!=(*seq.shape[:2],k):
            raise Unsupported("Wrong convolution history")
        seq = torch.cat((history,seq),-1)
    elif k:
        seq = F.pad(seq,(k,0))
    # Narrow one-token updates avoid a full grouped convolution launch.
    if x.shape[1]==1:
        y = (seq*weight[:,0]).sum(-1)
        if bias is not None:
            y = y+bias
        y = y.unsqueeze(1)
    else:
        y = F.conv1d(seq,weight,bias,groups=x.shape[-1]).transpose(1,2)
    return F.silu(y),seq[:,:,x.shape[1]:].clone()
