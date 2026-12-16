"""Perspective Gaussian rendering in OpenCV coordinates, real SH degrees 0 and 1."""
import math
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from .runtime import Adapter, Unsupported, dispatch
from .spatial import _base


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


def _project(xyz, scale, quat, opacity, sh, camera, size, focal, *, radii_only=False):
    """Torch projection for autograd. Columns of each rotation are principal axes."""
    h, w = size
    fx, fy = focal
    r, t = camera[:, :3], camera[:, 3]
    pos = xyz @ r.T + t
    z = pos[:, 2].clamp_min(.2)
    x, y = pos[:, 0]/z, pos[:, 1]/z
    mu = torch.stack((fx*x + (w-1)/2, fy*y + (h-1)/2), 1)
    a, b, c, d = F.normalize(quat, dim=1).unbind(1)
    basis = torch.stack((1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c),
                         2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b),
                         2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)), 1).reshape(-1,3,3)
    axes = (r @ basis) * scale[:,None]
    u = x.clamp(-.65*w/fx, .65*w/fx)
    v = y.clamp(-.65*h/fy, .65*h/fy)
    dx = (axes[:,0] - u[:,None]*axes[:,2]) * (fx/z)[:,None]
    dy = (axes[:,1] - v[:,None]*axes[:,2]) * (fy/z)[:,None]
    xx, xy, yy = (dx*dx).sum(1)+.3, (dx*dy).sum(1), (dy*dy).sum(1)+.3
    det = xx*yy-xy*xy
    if radii_only:
        # Legacy two-output rasterizer uses a three-sigma radius and 16-pixel bins.
        mid = (xx+yy)*.5
        radius = (3*(mid+(mid.square()-det).clamp_min(.1).sqrt()).sqrt()).ceil()
        if not (radius < 2**30).all().item():
            raise Unsupported("Unrepresentable screen radius")
        extent = mu.new_tensor([(w+15)//16, (h+15)//16])
        low = ((mu-radius[:,None])/16).trunc().clamp_min(0).minimum(extent)
        high = ((mu+radius[:,None]+15)/16).trunc().clamp_min(0).minimum(extent)
        visible = (pos[:,2]>.2) & (det>0) & (high>low).all(1)
        return torch.where(visible,radius,0).to(torch.int32)
    conic = torch.stack((yy,-xy,xx),1) / det.clamp_min(1e-12)[:,None]
    rgb = .5 + .28209479177387814 * sh[:,0]
    if sh.shape[1] == 4:
        i, j, k = F.normalize(pos@r,dim=1).unbind(1)
        rgb = rgb + .4886025119029199 * (torch.stack((-j,k,-i),1)[:,:,None]*sh[:,1:]).sum(1)
    op = opacity * ((pos[:,2] > .2) & (det > 0))[:,None]
    # Keep the same layout as the shader. Its tile bounds are unnecessary
    # here and sqrt(0) would make gradients undefined on transparent points.
    return torch.cat((mu, torch.zeros_like(mu), conic, op, rgb.clamp_min(0), z[:,None]),1)


def _torch_render(xyz, scale, quat, opacity, sh, camera, size, focal, bg):
    h, w = size
    points = _project(xyz, scale, quat, opacity, sh, camera, size, focal)
    points = points.index_select(0, points[:,11].argsort(stable=True))
    # Chunk the pixels. This deliberately evaluates every Gaussian per pixel.
    # Use small crops for gradient checks, since autograd retains intermediates.
    y, x = torch.meshgrid(torch.arange(h, device=xyz.device, dtype=xyz.dtype),
                          torch.arange(w, device=xyz.device, dtype=xyz.dtype), indexing="ij")
    rgb = []
    for pixels in torch.stack((x,y), -1).reshape(-1,2).split(max(1, 524288//len(points))):
        dx, dy = (pixels[:,None] - points[None,:,:2]).unbind(-1)
        a, b, c = points[:,4:7].unbind(1)
        power = -.5*(a*dx*dx + 2*b*dx*dy + c*dy*dy)
        alpha = (points[:,7]*power.clamp_max(0).exp()).clamp_max(.99)
        alpha = torch.where(alpha >= 1/255, alpha, 0.)
        remaining = (1-alpha).cumprod(1)
        before = torch.cat((torch.ones_like(remaining[:,:1]), remaining[:,:-1]),1)
        weights = torch.where(remaining >= 1e-4, before*alpha, 0.)
        rgb.append(weights @ points[:,8:11] + (1-weights.sum(1, keepdim=True))*bg)
    return torch.cat(rgb).reshape(h,w,3)


def _metal_render(xyz, scale, quat, opacity, sh, camera, size, focal, bg):
    lib = _library()
    n, (h, w) = len(xyz), size
    packed = torch.cat((xyz, scale, quat, opacity, sh.flatten(1)),1).contiguous()
    projected = xyz.new_empty((n,12))
    depth = xyz.new_empty(n)
    lib.project(projected, depth, packed, _base(camera), packed.shape[1], w, h,
                *focal, threads=n)
    order = torch.argsort(depth, stable=True)
    rows = projected.index_select(0, order)
    words = (n+31)//32
    tiles = ((w+7)//8)*((h+7)//8)
    masks = torch.empty((tiles,words),dtype=torch.int32,device=xyz.device)
    lib.bin_tiles(masks, rows, n, (w+7)//8, words, threads=masks.numel()*32, group_size=128)
    out = xyz.new_empty((h,w,3))
    lib.composite(out, masks, rows, _base(bg), w, h, words, threads=tiles*64, group_size=64)
    return out


TORCH = Adapter("torch", _torch_render)


def rasterize(xyz, scale, quat, opacity, sh, camera, size, focal, background=None):
    """Render [H,W,3] unclipped RGB. Points [N,3], scales [N,3] in world units,
    quaternions [N,4] in WXYZ order, opacity [N,1] in [0,1], SH [N,1 or 4,3].
    Rigid world-to-camera [3,4], optical center at image center, (fx,fy) in pixels.
    Finite inputs only. Use no_grad/inference_mode for the fast MPS path.
    """
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz)
            or xyz.dtype not in (torch.float32, torch.float64)
            or (xyz.device.type == "mps" and xyz.dtype != torch.float32)):
        raise Unsupported("Expected FP32 point clouds or double precision CPU inputs")
    n = len(xyz)
    bg = xyz.new_ones(3) if background is None else background
    for value, shape in ((scale,(n,3)), (quat,(n,4)), (opacity,(n,1)), (sh,None),
                         (camera,(3,4)), (bg,(3,))):
        if (value.device != xyz.device or value.dtype != xyz.dtype
                or (shape and value.shape != shape)):
            raise Unsupported("Incompatible Gaussian inputs")
    if (sh.shape not in ((n,1,3),(n,4,3)) or len(size)!=2 or len(focal)!=2
            or any(type(v) is not int or v<=0 for v in size)
            or any(not math.isfinite(v) or v<=0 for v in focal)):
        raise Unsupported("Use SH degree 0 or 1 and positive size and focal lengths")
    h, w = size
    if n*23 >= 2**31 or h*w*3 >= 2**31 or ((w+7)//8)*((h+7)//8)*((n+31)//32)*32 >= 2**32:
        raise Unsupported("Image or visibility mask exceeds Metal indexing limits")
    args = (xyz, scale, quat, opacity, sh, camera, size, tuple(map(float, focal)), bg)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (*args[:6], bg)):
        return _torch_render(*args)
    route = Adapter("metal", _metal_render) if xyz.device.type == "mps" else TORCH
    with torch.no_grad():
        return dispatch("gaussian_rasterize", route, *args, output_shape=(h,w,3))
