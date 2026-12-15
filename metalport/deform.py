"""Inference subset of MMCV modulated deformable convolution (DCNv2)."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _pair
from .runtime import Adapter, Unsupported, dispatch


def _vision(x, offset, mask, weight, bias, stride, padding, dilation, groups, dg):
    from torchvision.ops import deform_conv2d
    # Older Metal backends take raw buffer pointers. Isolate sliced, contiguous views.
    def base(t):
        return t.clone() if t.storage_offset() else t
    return deform_conv2d(base(x), base(offset), base(weight), bias, stride,
                         padding, dilation, base(mask))


def grid_reference(x, offset, mask, weight, bias, stride, padding, dilation, groups, dg):
    """Independent bilinear sampling and grouped linear combination, for verification."""
    n, c, h, w = x.shape
    co, _, kh, kw = weight.shape
    oh, ow = offset.shape[-2:]
    pts = kh * kw
    ar = lambda k: torch.arange(k, device=x.device, dtype=x.dtype)
    oy, ox = torch.meshgrid(ar(oh), ar(ow), indexing="ij")
    ky, kx = torch.meshgrid(ar(kh), ar(kw), indexing="ij")
    dy, dx = offset.reshape(n, dg, pts, 2, oh, ow).unbind(3)
    y = oy * stride[0] - padding[0] + ky.reshape(-1,1,1)*dilation[0] + dy
    xcoord = ox * stride[1] - padding[1] + kx.reshape(-1,1,1)*dilation[1] + dx
    grid = torch.stack(((2*xcoord+1)/w - 1, (2*y+1)/h - 1), -1)
    patches = F.grid_sample(x.reshape(n*dg, c//dg, h, w),
                            grid.reshape(n*dg, pts*oh, ow, 2),
                            align_corners=False, padding_mode="zeros")
    patches = patches.reshape(n,dg,c//dg,pts,oh,ow) * mask.reshape(n,dg,1,pts,oh,ow)
    return F.conv2d(patches.reshape(n,c*pts,oh,ow), weight.reshape(co,-1,1,1),
                    bias, groups=groups)


def modulated_deform_conv2d(input, offset, mask, weight, bias=None, stride=1,
                             padding=0, dilation=1, groups=1, deform_groups=1):
    x = input
    stride, padding, dilation = map(_pair, (stride, padding, dilation))
    if any(len(v) != 2 for v in (stride, padding, dilation)) or min(*stride,*dilation,groups,deform_groups) <= 0 or min(padding)<0:
        raise ValueError("Invalid DCNv2 geometry")
    if x.ndim != 4 or weight.ndim != 4 or min(*x.shape, *weight.shape) <= 0:
        raise ValueError("Expected nonempty NCHW and OIHW tensors")
    n,c,h,w = x.shape
    co,ci,kh,kw = weight.shape
    oh = (h+2*padding[0]-dilation[0]*(kh-1)-1)//stride[0]+1
    ow = (w+2*padding[1]-dilation[1]*(kw-1)-1)//stride[1]+1
    taps = kh*kw*deform_groups
    if (min(oh,ow) < 1 or c != ci*groups or co % groups or c % deform_groups
            or offset.shape != (n,2*taps,oh,ow) or mask.shape != (n,taps,oh,ow)
            or (bias is not None and bias.shape != (co,))):
        raise ValueError("Inconsistent group count, kernel, offset, mask or bias shape")
    tensors = (offset, mask, weight, bias)
    if (x.device.type not in {"mps","cpu"} or x.dtype != torch.float32
            or any(t is not None and (t.dtype != x.dtype or t.device != x.device) for t in tensors)):
        raise Unsupported("DCNv2 requires FP32 tensors on one CPU or MPS device")
    if n*c*kh*kw*oh*ow >= 2**31:
        raise Unsupported("DCNv2 column buffer exceeds index range")
    return dispatch("modulated_deform_conv2d", Adapter("torchvision", _vision),
                    x, offset, mask, weight, bias, stride, padding, dilation, groups,
                    deform_groups, output_shape=(n,co,oh,ow))


class ModulatedDeformConv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, deform_groups=1, bias=True):
        if not isinstance(bias, bool):
            raise Unsupported("Specify DCNv2 bias explicitly as a boolean")
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.deform_groups = deform_groups

    def forward(self, x, offset, mask):
        return modulated_deform_conv2d(x, offset, mask, self.weight, self.bias,
                                        self.stride, self.padding, self.dilation,
                                        self.groups, self.deform_groups)
