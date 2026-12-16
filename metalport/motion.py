"""Inference operators for optical flow and adaptive frame interpolation."""
import torch
from torch.nn import functional as F
from .splat import softsplat, softsplat_func
from .runtime import Adapter, Unsupported, dispatch


def _validate(first, *others):
    for x in (first, *others):
        if (x.ndim != 4 or min(x.shape) < 1 or x.dtype != torch.float32
                or x.device != first.device or x.device.type not in {"mps", "cpu"}):
            raise Unsupported("Expected nonempty NCHW FP32 tensors on one CPU or MPS device")


def _shifted(a, b, radius, stride, dilation):
    # Factor out a shared stride before padding. Flow models may instead
    # use a dense output grid with a larger step between displacements.
    if stride == dilation:
        a = a[:, :, ::stride, ::stride].contiguous()
        b = b[:, :, ::stride, ::stride]
        stride = dilation = 1
    a = a[:, :, ::stride, ::stride]
    b = F.pad(b, (radius*dilation,)*4)
    h, w = a.shape[-2:]
    size = radius*2 + 1
    # Avoid a full (N,C,H,W,K,K) temporary at the finest pyramid level.
    offsets = range(0, size*dilation, dilation)
    return torch.stack([(a * b[..., y:y+h*stride:stride, x:x+w*stride:stride]).mean(1)
                        for y in offsets for x in offsets], dim=1)


def cost_volume(a, b, radius, stride=1, dilation=None):
    """Mean channel product with zero extension and row-major displacements."""
    _validate(a, b)
    if dilation is None:
        dilation = stride
    if (a.shape != b.shape or type(radius) is not int or radius < 0
            or any(type(k) is not int or k < 1 for k in (stride, dilation))):
        raise ValueError("Expected equal shapes, a nonnegative radius and positive stride and dilation")
    n, _, h, w = a.shape
    shape = n, (2*radius+1)**2, (h-1)//stride+1, (w-1)//stride+1
    return dispatch("cost_volume", Adapter("shifted", _shifted), a, b, radius, stride, dilation,
                    output_shape=shape)


def correlate4(tenOne, tenTwo):
    return cost_volume(tenOne, tenTwo, 4)


def correlate3(tenOne, tenTwo, intStride):
    return cost_volume(tenOne, tenTwo, 3, intStride)


def correlate10(tenOne, tenTwo):
    return cost_volume(tenOne, tenTwo, 10, dilation=2)


class Correlation10(torch.nn.Module):
    forward = staticmethod(correlate10)


class Correlation4(torch.nn.Module):
    forward = staticmethod(correlate4)


class Correlation3(torch.nn.Module):
    forward = staticmethod(correlate3)


def _tiled(image, vertical, horizontal):
    n, c = image.shape[:2]
    _, kh, h, w = vertical.shape
    kw = horizontal.shape[1]
    # Each output pixel has its own pair of filters. Reuse overlapping windows
    # as views, limiting the largest broadcast product to about 16 MiB per tile.
    pixels = max(1, (16 << 20) // (image.element_size()*n*c*kh*kw))
    cols = min(w, pixels)
    rows = max(1, pixels // cols)
    result = image.new_empty((n, c, h, w))
    for y in range(0, h, rows):
        for x in range(0, w, cols):
            ys, xs = slice(y,y+rows), slice(x,x+cols)
            patch = image[..., y:y+rows+kh-1, x:x+cols+kw-1].unfold(2,kh,1).unfold(3,kw,1)
            hor = horizontal[:, :, ys, xs].movedim(1, -1)
            ver = vertical[:, :, ys, xs].movedim(1, -1)
            sums = (patch * hor[:, None, :, :, None, :]).sum(-1)
            result[..., ys, xs] = (sums * ver[:, None]).sum(-1)
    return result


def adaptive_separable(image, vertical, horizontal):
    _validate(image, vertical, horizontal)
    n, c, ih, iw = image.shape
    batch, kh, h, w = vertical.shape
    kw = horizontal.shape[1]
    if (batch != n or horizontal.shape != (n,kw,h,w) or
            ih != h+kh-1 or iw != w+kw-1):
        raise ValueError("Input must be padded for the predicted per-pixel filters")
    return dispatch("adaptive_separable", Adapter("tiled", _tiled), image, vertical, horizontal,
                    output_shape=(n,c,h,w))


class Separable:
    @staticmethod
    def apply(tenIn, tenVer, tenHor):
        return adaptive_separable(tenIn, tenVer, tenHor)
