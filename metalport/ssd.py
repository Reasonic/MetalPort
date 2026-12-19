"""Mamba-2 single-device inference over grouped sequences."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .runtime import Unsupported, record
from .state_scan import _validate, recurrence


def _norm(x,weight,bias,z,eps,size,before,rms):
    _validate(x,weight,bias,z,required=1)
    if x.ndim<1:
        raise Unsupported("Expected a hidden dimension")
    d=x.size(-1)
    size=d if size is None else size
    if (type(size) is not int or size<=0 or d%size or weight.shape!=(d,)
            or (bias is not None and bias.shape!=weight.shape) or (z is not None and z.shape!=x.shape)):
        raise Unsupported("Incompatible grouped norm, gate or affine vector")
    v=x.float()
    if z is not None and not before:
        v=v*F.silu(z.float())
    v=v.reshape(*v.shape[:-1],d//size,size)
    if rms:
        v=v*torch.rsqrt(v.square().mean(-1,keepdim=True)+eps)
    else:
        v=F.layer_norm(v,(size,),eps=eps)
    v=v.reshape_as(x)*weight.float()
    if bias is not None:
        v=v+bias.float()
    if z is not None and before:
        v=v*F.silu(z.float())
    record("gated_norm/fp32")
    return v.to(x.dtype)


class RMSNorm(nn.Module):
    rms=True

    def __init__(self,hidden_size,eps=1e-5,group_size=None,norm_before_gate=True,device=None,dtype=None):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(hidden_size,device=device,dtype=dtype))
        self.bias=None if self.rms else nn.Parameter(torch.zeros_like(self.weight))
        self.eps,self.group_size,self.norm_before_gate=eps,group_size,norm_before_gate

    def forward(self,x,z=None):
        return _norm(x,self.weight,self.bias,z,self.eps,self.group_size,self.norm_before_gate,self.rms)


class LayerNorm(RMSNorm):
    rms=False


def mamba_chunk_scan_combined(x,dt,A,B,C,chunk_size,D=None,z=None,dt_bias=None,initial_states=None,
                              seq_idx=None,cu_seqlens=None,dt_softplus=False,dt_limit=(0.,math.inf),
                              return_final_states=False,return_varlen_states=False):
    _validate(x,dt,A,B,C,D,z,dt_bias,initial_states,required=4)
    if (type(chunk_size) is not int or chunk_size<1 or x.ndim!=4 or A.shape!=(x.shape[2],)
            or dt.shape!=x.shape[:3] or (dt_bias is not None and dt_bias.shape!=A.shape)
            or len(dt_limit)!=2 or not 0<=dt_limit[0]<=dt_limit[1]
            or return_varlen_states and cu_seqlens is None):
        raise Unsupported("Expected valid SSD geometry and explicit boundaries for packed returns")
    step=dt.float()
    if dt_bias is not None:
        step=step+dt_bias.float()
    if dt_softplus:
        step=F.softplus(step)
    if tuple(dt_limit)!=(0.,math.inf):
        step=step.clamp(*dt_limit)
    # The recurrent algorithm has no dependence on the upstream tiling parameter.
    out,last=recurrence(x,step,A,B,C,D,z,initial_states,seq_idx,
                        cu_seqlens=cu_seqlens if return_varlen_states else None)
    if return_varlen_states:
        return (out,last[-1:].clone(),last) if return_final_states else (out,last)
    return (out,last) if return_final_states else out


def _conv(x,w,bias,seq):
    n,t,d=x.shape
    k=w.size(1)
    if seq is None:
        return F.conv1d(x.transpose(1,2),w[:,None],bias,groups=d,padding=k-1)[...,:t].transpose(1,2)
    if seq.dtype!=torch.int32 or seq.shape!=(n,t) or seq.device!=x.device:
        raise Unsupported("Expected contiguous runs of int32 segment IDs")
    # Comparing run numbers also handles a reused ID after an intervening segment.
    runs=F.pad((seq[:,1:]!=seq[:,:-1]).int().cumsum(1,dtype=torch.int32),(1,0))
    out=x*w[:,-1]
    for j in range(1,min(k,t)):
        v=x[:,:-j].masked_fill((runs[:,j:]!=runs[:,:-j])[...,None],0.)
        out[:,j:]+=v*w[:,-1-j]
    return out if bias is None else out+bias


def mamba_split_conv1d_scan_combined(zxbcdt,conv1d_weight,conv1d_bias,dt_bias,A,D,chunk_size,
                                      initial_states=None,seq_idx=None,dt_limit=(0.,math.inf),
                                      return_final_states=False,activation="silu",rmsnorm_weight=None,
                                      rmsnorm_eps=1e-6,outproj_weight=None,outproj_bias=None,headdim=None,
                                      ngroups=1,norm_before_gate=True):
    _validate(zxbcdt,conv1d_weight,A,D,conv1d_bias,dt_bias,rmsnorm_weight,outproj_weight,outproj_bias,required=3)
    if (zxbcdt.ndim!=3 or conv1d_weight.ndim!=2 or activation not in ('silu','swish') or
            type(ngroups) is not int or ngroups<=0 or D is None or D.ndim not in (1,2)):
        raise Unsupported("Expected a packed SSD projection, depthwise weights and a supported gate")
    n,t,total=zxbcdt.shape
    h=D.shape[0]
    p=D.shape[1] if D.ndim==2 else headdim
    if type(p) is not int or p<1 or h%ngroups or (D.ndim==2 and headdim not in (None,p)):
        raise Unsupported("Invalid head geometry")
    dim=h*p
    channels=conv1d_weight.size(0)
    s,rem=divmod(channels-dim,2*ngroups)
    extra,odd=divmod(total-channels-dim-h,2)
    if (rem or s<1 or s>256 or odd or extra<0 or (conv1d_bias is not None and conv1d_bias.shape!=(channels,))
            or (outproj_weight is None and outproj_bias is not None)):
        raise Unsupported("Inconsistent convolution or projection layout")
    z0,x0,z,xbc,dt=zxbcdt.split((extra,extra,dim,channels,h),-1)
    xbc=F.silu(_conv(xbc,conv1d_weight,conv1d_bias,seq_idx))
    x,b,c=xbc.split((dim,ngroups*s,ngroups*s),-1)
    y,last=mamba_chunk_scan_combined(x.reshape(n,t,h,p),dt,A,b.reshape(n,t,ngroups,s),c.reshape(n,t,ngroups,s),
        chunk_size,D,None if rmsnorm_weight is not None else z.reshape(n,t,h,p),dt_bias,initial_states,
        seq_idx,dt_softplus=True,dt_limit=dt_limit,return_final_states=True)
    y=y.flatten(2)
    if rmsnorm_weight is not None:
        y=_norm(y,rmsnorm_weight,None,z,rmsnorm_eps,dim//ngroups,norm_before_gate,True)
    if extra:
        y=torch.cat((F.silu(z0)*x0,y),-1)
    if outproj_weight is not None:
        y=F.linear(y,outproj_weight,outproj_bias)
    record("ssd_split/torch")
    return (y,last) if return_final_states else y
