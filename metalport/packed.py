"""Explicit weight-only INT4 checkpoint layouts. Decode once to a dense matrix."""
from functools import lru_cache
from pathlib import Path
import torch
from .runtime import Unsupported, check_inference, record


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix('.metal').read_text())


def _require(ok):
    if not ok:
        raise Unsupported("Invalid packed INT4 checkpoint, layout, group indices or scale geometry")


def unpack(state,prefix,*,layout,group_size,device):
    """Decode a validated CPU state mapping into one FP32 MPS projection."""
    formats=('gptq-v1','awq-gemm','marlin')
    _require(layout in formats and torch.device(device).type=='mps' and type(group_size) is int)
    marlin=layout=='marlin'
    def field(key,dtypes,rank=2):
        t=state.get(prefix+'.'+key)
        _require(isinstance(t,torch.Tensor) and t.device.type=='cpu' and t.dtype in dtypes
                 and t.ndim==rank and t.layout==torch.strided and 0<t.numel()<2**31)
        return t.contiguous()
    words=field('B' if marlin else 'qweight',(torch.int32,))
    scales=field('s' if marlin else 'scales',(torch.float16,torch.float32,torch.bfloat16)).float()
    groups,n=scales.shape
    k=words.size(0)*(16 if marlin else 8 if layout=='gptq-v1' else 1)
    size=k if group_size==-1 else group_size
    _require(k*n<2**31 and n%8==0 and size>0 and groups==(k+size-1)//size
             and torch.isfinite(scales).all() and (scales>0).all())
    if marlin:
        _require(k%128==0 and n%256==0 and size in (128,k) and words.size(1)==2*n)
        zeros=torch.zeros(1,dtype=torch.int32)
    else:
        zeros=field('qzeros',(torch.int32,))
        _require(zeros.shape==(groups,n//8) and words.size(1)==(n if layout=='gptq-v1' else n//8))
    if layout=='gptq-v1':
        ids=field('g_idx',(torch.int32,),1)
        _require(ids.shape==(k,) and ids.min()>=0 and ids.max()<groups)
    else:
        _require(prefix+'.g_idx' not in state)
        ids=torch.arange(k,dtype=torch.int32)//size
    out=torch.empty(n,k,device=device,dtype=torch.float32)
    check_inference('unpack4',out)
    args=[t.to(device) for t in (words,zeros,scales,ids)]
    _library().unpack4(out,*args,k,n,formats.index(layout),int(groups==1),threads=k*n)
    record('int4/'+layout)
    return out


def unpack_state_dict(state,*,layout,group_size,device):
    """Return a new mapping. Preserve unrelated parameters, including biases."""
    suffix='.B' if layout=='marlin' else '.qweight'
    names=[k[:-len(suffix)] for k in state if k.endswith(suffix)]
    _require(names and all(name+'.weight' not in state for name in names))
    aux={'B','s'} if layout=='marlin' else {'qweight','scales','qzeros'}
    if layout=='gptq-v1':
        aux.add('g_idx')
    consumed={name+'.'+key for name in names for key in aux}
    result={k:v for k,v in state.items() if k not in consumed}
    for name in names:
        result[name+'.weight']=unpack(state,name,layout=layout,group_size=group_size,device=device)
    return result
