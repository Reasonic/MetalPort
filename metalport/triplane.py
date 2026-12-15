"""Regular-grid evaluation of concatenated XY/XZ/YZ features and an affine layer."""
from functools import lru_cache
from pathlib import Path
import torch
from torch.nn import functional as F
from .runtime import Unsupported, Adapter, dispatch
from .spatial import _base


def _project(planes,weight,bias,size):
    c=planes.shape[1]
    line=torch.linspace(-1,1,size,device=planes.device,dtype=torch.float32)
    i,j=torch.meshgrid(line,line,indexing="ij")
    grid=torch.stack((i,j),-1).expand(3,-1,-1,-1).contiguous()
    samples=F.grid_sample(planes.float(),grid,mode="bilinear",align_corners=False)
    # W [a;b;c] = Wa a + Wb b + Wc c. Compute only 3*size^2 matrix products.
    kernel=weight.float().view(-1,3,c).permute(1,2,0).contiguous()
    p=torch.bmm(samples.flatten(2).transpose(1,2).contiguous(),kernel)
    if bias is not None:
        p[0].add_(bias.float())
    return p.view(3,size,size,-1).to(planes.dtype)


def project_grid(planes,weight,bias,size):
    """Return [3,R,R,K] terms for first-layer preactivations, bias folded into XY."""
    if (planes.ndim!=4 or planes.shape[0]!=3 or min(planes.shape)<1
            or planes.device.type not in ("cpu","mps","cuda") or planes.dtype not in (torch.float16,torch.float32)
            or type(size)!=int or size<2 or weight.ndim!=2 or weight.shape[0]<1
            or weight.shape[1]!=3*planes.shape[1] or (bias is not None and bias.shape!=(weight.shape[0],))
            or any(t.device!=planes.device or t.dtype not in (torch.float16,torch.float32)
                   for t in (weight,bias) if t is not None)
            or 3*size*size*max(planes.shape[1],weight.shape[0])>=2**31):
        raise Unsupported("Expected XY, XZ, YZ planes [3,C,H,W] and dense weight [K,3*C]")
    return dispatch("triplane_project",Adapter("separable",_project),planes,weight,bias,size,
                    output_shape=(3,size,size,weight.shape[0]))


def grid_slabs(terms,chunk):
    """Generate dense x-major slabs within an approximate point budget."""
    if (terms.ndim!=4 or terms.shape[0]!=3 or terms.shape[1]!=terms.shape[2]
            or min(terms.shape)<1 or type(chunk)!=int or chunk<1):
        raise ValueError("Expected [3,R,R,K] and positive chunk")
    size=terms.shape[1]
    xy,xz,yz=terms.unbind()
    for a,b in zip(xy.split(max(1,chunk//(size*size))),xz.split(max(1,chunk//(size*size)))):
        yield (a[:,:,None,:]+b[:,None,:,:]+yz[None]).flatten(0,2)


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


def _activate(terms,start,stop):
    _,size,_,width=terms.shape
    out=terms.new_empty(((stop-start)*size*size,width),dtype=torch.float16)
    if terms.device.type=="cuda":
        from .cuda_geometry import launch
        launch("plane_silu",out.numel(),out,terms.contiguous(),size,width,start,out.numel())
    else:
        _library().plane_silu(out,_base(terms),size,width,start,threads=out.numel())
    return out


def silu_slabs(terms,chunk):
    """Fuse plane summation, FP16 conversion and SiLU for a half-precision decoder."""
    if (torch.is_grad_enabled() or terms.ndim!=4 or terms.shape[0]!=3 or terms.shape[1]!=terms.shape[2]
            or min(terms.shape)<1 or type(chunk)!=int or chunk<1 or terms.numel()>=2**31
            or terms.dtype!=torch.float32 or terms.device.type not in ("mps","cuda")):
        raise Unsupported("Expected projected FP32 [3,R,R,K] on MPS or CUDA in inference mode")
    size=terms.shape[1]
    step=max(1,chunk//(size*size))
    if min(step,size)*size*size*terms.shape[-1]>=2**31:
        raise Unsupported("Reduce the slab size to stay within int32 indexing")
    for start in range(0,size,step):
        yield _activate(terms,start,min(size,start+step))
