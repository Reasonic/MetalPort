"""Legacy two-output Gaussian rasterizer for centered perspective cameras."""
import math
from typing import NamedTuple
import torch

from .gaussian import _project,rasterize
from .runtime import check_inference,record,Unsupported


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    prefiltered: bool
    debug: bool


def _camera(s):
    # Upstream matrices multiply row vectors. Projection has a positive Z divisor.
    view,full=s.viewmatrix.T,s.projmatrix.T
    rot,offset=view[:3,:3],view[:3,3]
    eye=torch.eye(4,device=view.device)
    center=-(rot.T@offset)
    expected=torch.stack((view[0]/s.tanfovx,view[1]/s.tanfovy,view[2]))
    depth=full[2,:3]@rot[2]
    checks=[(view[3]-eye[3]).abs().amax(), (rot@rot.T-eye[:3,:3]).abs().amax(),
            (torch.linalg.cross(rot[0],rot[1])-rot[2]).abs().amax(),(s.campos-center).abs().amax(),
            (full[[0,1,3]]-expected).abs().amax(),(full[2,:3]-depth*rot[2]).abs().amax()]
    if not ((torch.stack(checks).amax()<=2e-5) & (depth>0) & (full[2,3]<depth*offset[2])).item():
        raise Unsupported("Expected rigid row-vector view, matching center and centered perspective")
    return view[:3].contiguous()


class GaussianRasterizer(torch.nn.Module):
    def __init__(self,raster_settings):
        super().__init__()
        if not isinstance(raster_settings,GaussianRasterizationSettings):
            raise Unsupported("Expected the two-output rasterizer settings")
        self.raster_settings=raster_settings

    def forward(self,means3D,means2D,opacities,shs=None,colors_precomp=None,
                scales=None,rotations=None,cov3D_precomp=None):
        s=self.raster_settings
        check_inference("gaussian_rasterizer",means3D)
        size=(s.image_height,s.image_width)
        if (s.prefiltered is not False or s.debug is not False or colors_precomp is not None
                or cov3D_precomp is not None or type(s.sh_degree)!=int or s.sh_degree not in (0,1)
                or any(type(v)!=int or not 0<v<=16384 for v in size)
                or any(type(v) not in (float,int) or not math.isfinite(v) or v<=0
                       for v in (s.tanfovx,s.tanfovy,s.scale_modifier))):
            raise Unsupported("Expected positive focal lengths and scales, SH 0 or 1, and no precomputation")
        n=means3D.shape[0] if means3D.ndim else 0
        fields=[(means3D,(n,3)),(means2D,(n,3)),(opacities,(n,1)),(scales,(n,3)),(rotations,(n,4)),
                (shs,(n,(s.sh_degree+1)**2,3)),(s.viewmatrix,(4,4)),(s.projmatrix,(4,4)),
                (s.bg,(3,)),(s.campos,(3,))]
        if (not 0<n<2**31//23 or means3D.device.type not in ('cpu','mps') or any(
                not isinstance(t,torch.Tensor) or t.layout!=torch.strided or t.dtype!=torch.float32
                or t.device!=means3D.device or t.shape!=shape for t,shape in fields)):
            raise Unsupported("Expected FP32 scene, screen placeholder and camera on one device")
        if not (torch.stack([t.isfinite().all() for t,_ in fields]).all() & (scales>0).all()
                & (opacities>=0).all() & (opacities<=1).all()
                & ((rotations.norm(dim=1)-1).abs()<1e-3).all()).item():
            raise Unsupported("Expected finite inputs, unit quaternions, positive scales and opacity in [0,1]")
        camera=_camera(s)
        focal=(s.image_width/(2*s.tanfovx),s.image_height/(2*s.tanfovy))
        scale=scales*s.scale_modifier
        radii=_project(means3D,scale,rotations,opacities,shs,camera,size,focal,radii_only=True)
        opacity=opacities*(radii>0)[:,None]
        image=rasterize(means3D,scale,rotations,opacity,shs,camera,size,focal,s.bg)
        record("rasterizer/legacy_pair")
        return image.permute(2,0,1).contiguous(),radii
