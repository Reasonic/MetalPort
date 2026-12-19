"""Grouped FP32 state recurrence shared by Mamba scan, SSD and token updates."""
from functools import lru_cache
from pathlib import Path
import torch
import torch.nn.functional as F

from .runtime import Unsupported, check_inference, record
from .spatial import _base


@lru_cache(maxsize=16)
def _library(parts,shared,packed=False):
    header=f'#define PARTS {parts}\n#define SHARED {int(shared)}\n#define PACKED {int(packed)}\n'
    return torch.mps.compile_shader(header+Path(__file__).with_suffix('.metal').read_text())


def _validate(x,*args,required=0):
    if not isinstance(x,torch.Tensor) or any(v is None for v in args[:required]):
        raise Unsupported("Missing a required state-space tensor")
    check_inference("grouped_scan",x)
    if (x.device.type not in ('mps','cpu') or
            any(not isinstance(t,torch.Tensor) or t.device!=x.device or t.layout!=torch.strided
                or not 0<t.numel()<2**31 or t.dtype not in (torch.float32,torch.float16,torch.bfloat16)
                for t in (x,*args) if t is not None)):
        raise Unsupported("Expected nonempty floating tensors on a single inference device")


def recurrence(x,dt,a,b,c,skip=None,z=None,initial=None,seq=None,*,cu_seqlens=None):
    """x[B,T,H,P], dt[B,T,H] or [B,T,H,P], b,c[B,T,G,S]."""
    _validate(x,dt,a,b,c,skip,z,initial,required=4)
    if x.ndim!=4 or b.ndim!=4 or c.shape!=b.shape:
        raise Unsupported("Expected BTHP values and matching BTGS coefficients")
    n,t,h,p=x.shape
    g,s=b.shape[-2:]
    shared=a.ndim==1
    if (s>256 or h%g or b.shape[:2]!=(n,t) or n*h*p*s>=2**31 or n*h*p*32>=2**32
            or dt.shape!=((n,t,h) if shared else x.shape) or a.shape!=((h,) if shared else (h,p,s))
            or (skip is not None and skip.shape not in ((h,),(h,p)))
            or (z is not None and z.shape!=x.shape)
            or (initial is not None and initial.shape!=(n,h,p,s))
            or (seq is not None and (seq.shape!=(n,t) or seq.device!=x.device or seq.dtype!=torch.int32))):
        raise Unsupported("Incompatible state, groups, time steps, skip, gate or int32 sequence IDs")
    packed=cu_seqlens is not None
    if packed:
        from .causal_conv import _packed_offsets
        if n!=1 or initial is not None or seq is None:
            raise Unsupported("Packed state returns require one stream, sequence ids and zero initial states")
        bounds=_packed_offsets(cu_seqlens,t,x.device)
        n=len(bounds)-1
        if n*h*p*s>=2**31 or n*h*p*32>=2**32:
            raise Unsupported("Packed state or launch exceeds the indexing limit")
        # Check for an exact partition before indexing. Never use unchecked
        # labels to address a caller's output buffer.
        offsets=torch.tensor(bounds,dtype=torch.int32,device=x.device)
        starts=offsets[:-1].long()
        labels=seq[0].index_select(0,starts).tolist()
        changes=torch.zeros(t,dtype=torch.bool,device=x.device)
        changes.index_fill_(0,starts,True)
        if (min(labels)<0 or len(set(labels))!=n or
                not torch.equal(changes[1:],seq[0,1:]!=seq[0,:-1])):
            raise Unsupported("Sequence labels and packed boundaries disagree")
        if not x.is_mps:
            chunks=[]
            for lo,hi in zip(bounds,bounds[1:]):
                chunks.append(recurrence(x[:,lo:hi],dt[:,lo:hi],a,b[:,lo:hi],c[:,lo:hi],
                                         skip,None if z is None else z[:,lo:hi]))
            record("grouped_scan/packed")
            return torch.cat([r[0] for r in chunks],1),torch.cat([r[1] for r in chunks])
        seq=offsets
    dtype=x.dtype
    x,dt,a,b,c=(v.float() for v in (x,dt,a,b,c))
    skip=x.new_zeros(h,p) if skip is None else skip.float().reshape(h,-1).expand(h,p)
    state=x.new_zeros(n,h,p,s) if initial is None else initial.float()
    if x.is_mps:
        out=torch.empty_like(x,memory_format=torch.contiguous_format)
        last=x.new_empty(n,h,p,s)
        ids=seq if seq is not None else torch.zeros(1,dtype=torch.int32,device=x.device)
        inputs=[_base(v) for v in (x,dt,a,b,c,skip,state,ids)]
        _library((s+31)//32,shared,packed).grouped_scan(out,last,*inputs,t,h,p,g,s,int(seq is not None),
                                               threads=n*h*p*32,group_size=128 if n*h*p%4==0 else 32)
        if packed:
            record("grouped_scan/packed")
        record("grouped_scan/metal")
    else:
        out=torch.empty_like(x)
        for i in range(t):
            if i and seq is not None:
                state=state.masked_fill((seq[:,i]!=seq[:,i-1])[:,None,None,None],0.)
            step=dt[:,i].reshape(n,h,-1,1)
            decay=(step*(a[:,None,None] if shared else a)).exp()
            bi=b[:,i].repeat_interleave(h//g,1)
            ci=c[:,i].repeat_interleave(h//g,1)
            state=decay*state+step*bi[:,:,None]*x[:,i,:,:,None]
            out[:,i]=(state*ci[:,:,None]).sum(-1)+skip*x[:,i]
        last=state
        record("grouped_scan/torch")
    if z is not None:
        out=out*F.silu(z.float())
    return out.to(dtype),last


def scan1(u,delta,A,B,C,D,z,delta_bias,delta_softplus,return_last_state):
    _validate(u,delta,A,B,C,D,z,delta_bias,required=4)
    if (u.ndim!=3 or delta.shape!=u.shape or A.ndim!=2 or
            B.ndim not in (3,4) or B.shape!=C.shape or
            (delta_bias is not None and delta_bias.shape!=(u.shape[1],)) or
            (z is not None and z.shape!=u.shape)):
        raise Unsupported("Expected BDL inputs and matched grouped B/C coefficients")
    steps=delta.float()
    if delta_bias is not None:
        steps=steps+delta_bias.float()[:,None]
    if delta_softplus:
        steps=F.softplus(steps)
    def coeff(v):
        return (v[:,None] if v.ndim==3 else v).permute(0,3,1,2)
    out,last=recurrence(u.transpose(1,2).unsqueeze(-1),steps.transpose(1,2).unsqueeze(-1),
                       A[:,None],coeff(B),coeff(C),D,None if z is None else z.transpose(1,2).unsqueeze(-1))
    y=out.squeeze(-1).transpose(1,2).contiguous()
    return (y,last.squeeze(2)) if return_last_state else y


def update(state,x,dt,A,B,C,D,z,dt_bias,dt_softplus):
    _validate(x,state,dt,A,B,C,D,z,dt_bias,required=5)
    single=x.ndim==2
    if (x.ndim not in (2,3) or dt.shape!=x.shape or state.shape[:-1]!=x.shape
            or A.shape!=state.shape[1:] or B.shape!=C.shape or B.ndim!=(2 if single else 3)
            or (dt_bias is not None and dt_bias.shape!=x.shape[1:])
            or (D is not None and D.shape!=x.shape[1:]) or (z is not None and z.shape!=x.shape)):
        raise Unsupported("Invalid single-token scan shapes")
    steps=dt.float()
    if dt_bias is not None:
        steps=steps+dt_bias.float()
    if dt_softplus:
        steps=F.softplus(steps)
    if single:
        x,steps,A,B,C=x[:,None],steps[:,None],A[None],B[:,None],C[:,None]
        if D is not None:
            D=D[None]
        if z is not None:
            z=z[:,None]
    current=state[:,None] if single else state
    y,next_state=recurrence(x[:,None],steps[:,None],A,B[:,None],C[:,None],D,
                           None if z is None else z[:,None],current)
    current.copy_(next_state)
    return y[:,0,0] if single else y[:,0]
