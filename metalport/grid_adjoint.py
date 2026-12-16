"""FP32 grid sampling and direct ATen gradient calls for inference. No autograd registration."""
from functools import lru_cache
from pathlib import Path
import torch

from .runtime import Unsupported, check_inference, record
from .spatial import _base


@lru_cache(maxsize=1)
def _shader():
    return torch.mps.compile_shader(Path(__file__).with_suffix('.metal').read_text())


def apply(grad,image,grid,mode,padding,align,mask):
    check_inference('grid_adjoint',image)
    if (any(t.layout!=torch.strided or t.ndim!=4 or t.device!=image.device or t.dtype!=torch.float32
            or not 0<t.numel()<2**31 for t in (image,grid,grad)) or not image.is_mps
            or mode not in (0,1) or padding not in (0,1,2) or type(align) is not bool
            or not isinstance(mask,(list,tuple)) or len(mask)!=2 or any(type(v) is not bool for v in mask)):
        raise Unsupported("Expected FP32 MPS 2D bilinear or nearest grid gradients")
    n,c,h,w=image.shape
    if (grad.shape[:2]!=(n,c) or grid.shape!=(n,*grad.shape[2:],2)
            or max(h,w)>2**20 or not (grid.abs()<=128).all().item()):
        raise Unsupported("Invalid gradient shape or normalized coordinates outside supported range")
    if mask[0] and torch.are_deterministic_algorithms_enabled():
        raise Unsupported("Atomic input gradients cannot guarantee deterministic ordering")
    dx=image.new_zeros(image.shape if mask[0] else (1,))
    dg=grid.new_empty(grid.shape)
    _shader().grid_adjoint(dx,dg,_base(grad),_base(image),_base(grid),c,h,w,grad.size(2)*grad.size(3),
                           mode,padding,int(align),int(mask[0]),threads=grid.numel()//2)
    record('grid_adjoint/metal')
    return (dx if mask[0] else None),dg


def forward(image,grid,mode,padding,align):
    """FP32 inference on logical NCHW images with arbitrary strided XY grids."""
    check_inference('grid_forward',image)
    if (any(t.layout!=torch.strided or t.ndim!=4 or t.device!=image.device or t.dtype!=torch.float32
            or t.is_neg() or not 0<t.numel()<2**31 for t in (image,grid)) or not image.is_mps
            or mode not in (0,1) or padding not in (0,1,2) or type(align) is not bool):
        raise Unsupported("Expected FP32 MPS images and 2D sampling coordinates")
    n,c,h,w=image.shape
    area=grid.size(1)*grid.size(2)
    if (grid.size(0)!=n or grid.size(3)!=2 or n*c*area>=2**31 or max(h,w)>2**20
            or (padding==2 and not (grid.abs()<=128).all().item())):
        raise Unsupported("Invalid 2D grid extents or unbounded reflection coordinates")
    out=image.new_empty((n,c,grid.size(1),grid.size(2)))
    _shader().grid_forward(out,_base(image),_base(grid),c,h,w,area,mode,padding,int(align),
                           threads=out.numel())
    record('grid_forward/metal')
    return out
