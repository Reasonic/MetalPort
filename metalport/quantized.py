"""Inference subset for packed bitsandbytes safetensors and row-scaled INT8."""
from dataclasses import dataclass
import json
import math
import torch
from torch import nn
from torch.nn import functional as F
from .runtime import Unsupported, check_inference, record

_TYPES={'float32':torch.float32,'float16':torch.float16,'bfloat16':torch.bfloat16}


def _require(ok):
    if not ok:
        raise Unsupported("Invalid or unsupported quantization state, dtype or layout")


def _vector(x,n):
    _require(isinstance(x,torch.Tensor) and x.dtype==torch.float32 and x.shape==(n,)
             and x.layout==torch.strided and x.isfinite().all().item())


@dataclass(frozen=True)
class QuantState:
    absmax: torch.Tensor
    code: torch.Tensor
    shape: tuple
    dtype: torch.dtype
    blocksize: int
    quant_type: str

    @classmethod
    def from_dict(cls,qs_dict,device):
        # Accept one weight's auxiliary tensors, with or without a shared prefix.
        d={}
        for k,v in qs_dict.items():
            key=k.split('.')[-1]
            _require(key not in d and isinstance(v,torch.Tensor) and v.device.type=='cpu')
            d[key]=v
        keys=[k for k in d if k.startswith('bitsandbytes__')]
        _require(len(keys)==1 and keys[0] in ('bitsandbytes__fp4','bitsandbytes__nf4'))
        raw=d.pop(keys[0])
        _require(raw.dtype==torch.uint8 and raw.ndim==1 and 0<len(raw)<=4096)
        try:
            meta=json.loads(bytes(raw.tolist()).decode('utf8'))
        except (ValueError,RecursionError) as exc:
            raise Unsupported("Malformed quantization metadata") from exc
        _require(isinstance(meta,dict))
        nested='nested_offset' in meta
        _require(set(meta)=={'blocksize','shape','dtype','quant_type'} |
                 ({'nested_blocksize','nested_dtype','nested_offset'} if nested else set()))
        _require(set(d)=={'absmax','quant_map'} | ({'nested_absmax','nested_quant_map'} if nested else set()))
        shape=meta['shape']
        b=meta['blocksize']
        _require(isinstance(shape,list) and len(shape)==2 and all(type(i) is int and i>0 for i in shape)
                 and math.prod(shape)<2**31 and type(b) is int and b in (64,128,256,512,1024,2048,4096)
                 and isinstance(meta['dtype'],str) and meta['dtype'] in _TYPES
                 and meta['quant_type']==keys[0].split('__')[1])
        code=d['quant_map']
        _vector(code,16)
        n=(math.prod(shape)+b-1)//b
        scales=d['absmax']
        if nested:
            offset=meta['nested_offset']
            _require(meta['nested_blocksize']==256 and meta['nested_dtype']=='float32'
                     and type(offset) in (float,int) and abs(offset)<3.4e38
                     and scales.dtype==torch.uint8 and scales.shape==(n,))
            _vector(d['nested_quant_map'],256)
            _vector(d['nested_absmax'],(n+255)//256)
            _require((d['nested_absmax']>=0).all())
            # Decode the compact scale metadata once on the checkpoint device.
            scales=d['nested_quant_map'][scales.long()]*d['nested_absmax'].repeat_interleave(256)[:n]+offset
        _vector(scales,n)
        _require((scales>=0).all() and torch.device(device).type in ('cpu','mps'))
        return cls(scales.to(device),code.to(device),tuple(shape),_TYPES[meta['dtype']],b,meta['quant_type'])


def dequantize_4bit(A,quant_state=None,absmax=None,out=None,blocksize=None,quant_type='fp4'):
    check_inference('dequantize_4bit',A)
    q=quant_state
    _require(isinstance(q,QuantState) and absmax is None and out is None and blocksize in (None,q.blocksize)
             and q.quant_type in ('nf4','fp4') and q.dtype in _TYPES.values()
             and A.device==q.code.device==q.absmax.device and A.device.type in ('cpu','mps')
             and A.is_contiguous() and A.dtype==torch.uint8 and A.ndim==2 and A.size(1)==1
             and 2*A.numel()==math.prod(q.shape) and len(q.shape)==2)
    _vector(q.code,16)
    _vector(q.absmax,(2*A.numel()+q.blocksize-1)//q.blocksize)
    packed=A.view(-1).int()
    codes=torch.stack((packed>>4,packed&15),1).reshape(-1)
    scale=q.absmax.repeat_interleave(q.blocksize)[:codes.numel()]
    y=(q.code[codes]*scale).reshape(q.shape).to(q.dtype)
    record('bnb/unpack4')
    return y


def int8_vectorwise_dequant(A,stats):
    check_inference('int8_vectorwise_dequant',A)
    _require(A.ndim==2 and A.dtype==torch.int8 and A.device==stats.device)
    _vector(stats,A.size(0))
    record('bnb/row8')
    return A.float()*(stats[:,None]/127.)


class Int8Linear(nn.Module):
    """Reference row-scaled INT8 inference. FP32 partial products and outlier add-back."""
    def __init__(self,weight,stats,bias=None,threshold=0.):
        super().__init__()
        _require(weight.ndim==2 and weight.dtype==torch.int8 and min(weight.shape)>0
                 and weight.device==stats.device and math.isfinite(threshold) and threshold>=0)
        _vector(stats,weight.size(0))
        _require((stats>=0).all() and (bias is None or (bias.shape==stats.shape and
                 bias.device==stats.device and bias.dtype==torch.float32)))
        self.register_buffer('weight',weight)
        self.register_buffer('SCB',stats)
        self.register_buffer('bias',bias)
        self.threshold=threshold

    def forward(self,x):
        check_inference('int8_linear',x)
        _require(x.dtype==torch.float32 and x.device==self.weight.device and x.ndim>=1
                 and x.numel()>0 and x.size(-1)==self.weight.size(1))
        a=x.reshape(-1,x.size(-1))
        with torch.autocast(device_type=x.device.type,enabled=False):
            mask=a.abs()>=self.threshold if self.threshold else None
            clean=a.masked_fill(mask,0.) if mask is not None else a
            scale=clean.abs().amax(1,keepdim=True)
            q=(clean*(127./scale.masked_fill(scale==0,1.))).round().clamp(-127,127)
            if mask is not None:
                cols=mask.any(0)
                q=q.masked_fill(cols[None],0.)
            # Each partial sum of at most 1024 INT8 products fits exactly in FP32.
            parts=None
            for j in range(0,q.size(1),1024):
                z=F.linear(q[:,j:j+1024],self.weight[:,j:j+1024].float())
                parts=z if parts is None else parts+z
            y=parts*(scale*self.SCB[None,:])*(1./(127.*127.))
            if self.bias is not None:
                y=y+self.bias
            if mask is not None:
                # A dense masked term avoids a host-visible nonzero count for every layer.
                routed=a.masked_fill(~cols[None,:],0.)
                y=y+F.linear(routed,self.weight.float())*(self.SCB[None,:]/127.)
                record('bnb/outliers')
        record('bnb/int8_emulated')
        return y.reshape(*x.shape[:-1],self.weight.size(0))


def load_linear(state,prefix,*,device,threshold=0.):
    """Load one explicitly selected linear layer from a CPU safetensors mapping."""
    key=prefix+'.weight'
    w=state[key]
    _require(w.device.type=='cpu' and torch.device(device).type in ('cpu','mps'))
    bias=state.get(prefix+'.bias')
    if bias is not None:
        _require(bias.device.type=='cpu' and bias.isfinite().all())
        bias=bias.to(device)
    if w.dtype==torch.int8:
        stats=state[prefix+'.SCB']
        _require(stats.device.type=='cpu' and prefix+'.weight_format' not in state)
        return Int8Linear(w.to(device),stats.to(device),bias,threshold)
    aux={k:v for k,v in state.items() if k.startswith(key+'.')}
    q=QuantState.from_dict(aux,device)
    decoded=dequantize_4bit(w.to(device),q)
    _require(decoded.isfinite().all() and (bias is None or
             (bias.shape==(decoded.size(0),) and bias.dtype==decoded.dtype)))
    layer=nn.Linear(decoded.size(1),decoded.size(0),bias=bias is not None,device='meta',dtype=decoded.dtype)
    layer.weight=nn.Parameter(decoded,requires_grad=False)
    if bias is not None:
        layer.bias=nn.Parameter(bias,requires_grad=False)
    return layer.eval()
