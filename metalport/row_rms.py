"""Per-row RMS output and reciprocal deviation with two checked weight conventions."""
from functools import lru_cache
from inspect import Parameter,Signature
from pathlib import Path
import math

import torch

from .runtime import Unsupported,check_inference,record

_TYPES={torch.float32:'float',torch.float16:'half',torch.bfloat16:'bfloat'}


@lru_cache(maxsize=6)
def _shader(dtype,offset):
    defines=f'#define T {_TYPES[dtype]}\n#define USE_OFFSET {int(offset)}\n'
    return torch.mps.compile_shader(defines+Path(__file__).with_suffix('.metal').read_text()).normalize


class RowRMS:
    def __init__(self,spec):
        names,self.roles,self.offset=spec
        self.signature=Signature(Parameter(n,Parameter.POSITIONAL_OR_KEYWORD) for n in names)

    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            warps=kwargs.pop('num_warps',4)
            params=self.signature.bind(*args,**kwargs).arguments
            values={role:params[name] for role,name in self.roles}
            x,w,y,r=[values[k] for k in ('x','weight','out','stats')]
            width,block,eps=[values[k] for k in ('width','block','eps')]
            wide=values.get('wide',False)
            if (type(width) is not int or type(block) is not int or not 0<width<=block<=65536
                    or block & (block-1) or type(eps) is not float or not 1.18e-38<=eps<=3.4e38
                    or not math.isfinite(eps) or type(warps) is not int or warps not in (1,2,4,8,16,32)
                    or type(wide) not in (int,bool) or wide not in (0,1)):
                raise Unsupported("Invalid row width, block, epsilon, warp count or indexing mode")
            if (not all(isinstance(t,torch.Tensor) and t.layout==torch.strided and not t.is_neg()
                        and t.device==x.device for t in (x,w,y,r)) or x.device.type not in ('cpu','mps')
                    or x.dtype not in _TYPES or x.dtype!=w.dtype or x.dtype!=y.dtype or r.dtype!=torch.float32
                    or x.ndim!=2 or x.shape[1]!=width or y.shape!=x.shape or w.shape!=(width,)
                    or r.shape!=(x.size(0),) or any(t.stride(-1)!=1 for t in (x,y,w,r))):
                raise Unsupported("Expected row matrices, matching weights and FP32 reciprocal deviations")
            rows=x.size(0)
            shape=grid(dict(params)) if callable(grid) else grid
            if (not isinstance(shape,tuple) or len(shape)!=1 or type(shape[0]) is not int
                    or shape[0]!=rows or rows<1 or rows*max(width,128)>=2**31):
                raise Unsupported("Expected one program per nonempty row within signed index limits")
            for key,t in [('x_stride',x),('out_stride',y),('stats_stride',r),('weight_stride',w)]:
                stride=values.get(key,1)
                if (type(stride) is not int or t.stride(0)!=stride or stride>=2**31
                        or (t.ndim==2 and (stride<width or (rows-1)*stride+width>=2**31))):
                    raise Unsupported("Row strides must match storage and cover complete nonoverlapping rows")
            if len({t.untyped_storage().data_ptr() for t in (x,w,y,r)})!=4:
                raise Unsupported("Use independent storage for RMS buffers")
            check_inference('triton.rms',x)
            if x.is_mps and all(t.is_contiguous() and not t.storage_offset() for t in (x,y,w,r)):
                _shader(x.dtype,self.offset)(y,r,x,w,width,eps,threads=rows*128,group_size=128)
                record('triton.rms/metal')
            else:
                v=x.float()
                inv=torch.rsqrt(v.square().mean(-1)+eps)
                normed=v*inv[:,None]
                result=normed*(w.float()+1.) if self.offset else normed.to(w.dtype)*w
                y.copy_(result)
                r.copy_(inv)
                record('triton.rms/torch')
        return launch
