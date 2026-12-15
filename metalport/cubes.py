"""Indexed classic marching cubes. CUDA-free XYZ grid order, high values inside."""
from functools import lru_cache
from pathlib import Path
import base64
import hashlib
import math
import torch
from .runtime import Unsupported
from .spatial import _base


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


@lru_cache(maxsize=8)
def _table(device):
    # Read the classic case table from the installed, BSD-licensed scikit-image.
    from skimage.measure import _marching_cubes_lewiner_luts as lut
    shape,encoded=lut.CASESCLASSIC
    data=base64.b64decode(encoded)
    if shape!=(256,16) or hashlib.sha256(data).hexdigest()!="19bf7699e214903d72c94c296546f2e31337d637a1e4b118c3108a0f428e809b":
        raise RuntimeError("Unsupported marching cubes table")
    t=torch.frombuffer(bytearray(data),dtype=torch.int8).reshape(shape).int()
    lengths=(t>=0).sum(1)
    if (lengths%3).any() or (t>11).any() or (t< -1).any() or (t[:,15]>=0).any():
        raise RuntimeError("Invalid marching cubes table")
    t[:,15]=lengths//3
    return t.to(device)


def marching_cubes(field,level):
    """Return [V,3] FP32 grid positions and [F,3] int32 indices on the input device.

    No axis permutation. Values >= level are inside. Classic ambiguous cases
    can differ from Lewiner extraction. Two output sizes are read on the host.
    """
    if (torch.is_grad_enabled() or field.ndim!=3 or field.dtype!=torch.float32
            or min(field.shape)<2 or field.numel()*15>=2**31 or not math.isfinite(level)
            or field.device.type not in ("cpu","mps","cuda")):
        raise Unsupported("Expected FP32 3D field within int32 indexing in inference mode")
    field=_base(field)
    if not field.isfinite().all().item():
        raise ValueError("Nonfinite scalar field")
    if field.device.type=="cpu":
        from skimage.measure import marching_cubes as extract
        if field.min()>=level or field.max()<level:
            return torch.empty(0,3),torch.empty(0,3,dtype=torch.int32)
        # scikit-image uses strict > for this table. Include equal samples.
        if (field==level).any():
            field=torch.where(field==level,torch.nextafter(field,torch.full_like(field,float("inf"))),field)
        v,f,_,_=extract(field.numpy().transpose(2,1,0).copy(),level,method="lorensen",gradient_direction="descent")
        return torch.from_numpy(v[:,::-1].copy()),torch.from_numpy(f.copy()).int()
    _,ny,nz=field.shape
    n=field.numel()
    table=_table(field.device)
    def run(name,*params):
        if field.device.type=="cuda":
            from .cuda_geometry import launch
            launch(name,n,*params)
        else:
            getattr(_library(),name)(*params,threads=n)
    counts=field.new_empty((2,n),dtype=torch.int32)
    cases=field.new_empty((n,),dtype=torch.int32)
    args=(ny,nz,n,float(level))
    run("classify",counts,cases,field,table,*args)
    offsets=counts.cumsum(1,dtype=torch.int32)
    nv,nf=offsets[:,-1].cpu().tolist()
    if not (0<=nv<=3*n and 0<=nf<=5*n):
        raise RuntimeError("Invalid mesh sizes")
    vertices=field.new_empty((nv,3))
    faces=field.new_empty((nf,3),dtype=torch.int32)
    if nv and nf:
        run("emit_mesh",vertices,faces,offsets,cases,field,table,*args)
    return vertices,faces
