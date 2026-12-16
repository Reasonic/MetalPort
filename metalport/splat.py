"""FP32 bilinear forward warping for inference, with zero extension."""
from functools import lru_cache
from pathlib import Path

import torch

from .runtime import Adapter, Unsupported, dispatch
from .spatial import _base


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


def _metal(x, coords, normalized):
    out = x.new_zeros(x.shape)
    _library().splat(out, _base(x), _base(coords), *x.shape[1:], int(normalized), threads=x.numel())
    return out


def _scatter(x, coords, normalized):
    n, c, h, w = x.shape
    if normalized:
        gx, gy = coords.unbind(-1)
        px, py = ((gx+1)*w-1)*.5, ((gy+1)*h-1)*.5
    else:
        px = coords[:, 0] + torch.arange(w, device=x.device, dtype=x.dtype)
        py = coords[:, 1] + torch.arange(h, device=x.device, dtype=x.dtype)[:, None]
    valid = (px > -1) & (px < w) & (py > -1) & (py < h)
    px, py = px.masked_fill(~valid, 0), py.masked_fill(~valid, 0)
    left, top = px.floor(), py.floor()
    dx, dy = px-left, py-top
    result = x.new_zeros(n, c, h*w)
    for row, wy in ((top, 1-dy), (top+1, dy)):
        for col, wx in ((left, 1-dx), (left+1, dx)):
            keep = valid & (row >= 0) & (row < h) & (col >= 0) & (col < w)
            index = (row.long()*w + col.long()).masked_fill(~keep, 0)
            contribution = (x * (wy*wx)[:, None]).masked_fill(~keep[:, None], 0)
            result.scatter_add_(2, index.reshape(n, 1, -1).expand(-1, c, -1), contribution.flatten(2))
    return result.reshape_as(x)


def deposit(x, coords, *, normalized=False):
    if x.ndim != 4 or min(x.shape) < 1 or x.device.type not in ("cpu", "mps"):
        raise Unsupported("Splat expects nonempty NCHW input on CPU or MPS")
    n, _, h, w = x.shape
    shape = (n, h, w, 2) if normalized else (n, 2, h, w)
    if (coords.shape != shape or x.device != coords.device or
            x.dtype != torch.float32 or coords.dtype != x.dtype or
            max(x.numel(), coords.numel()) >= 2**31):
        raise Unsupported("Splat requires matched FP32 tensors and 32-bit indexing")
    if x.is_mps and torch.are_deterministic_algorithms_enabled():
        raise Unsupported("Atomic splatting cannot guarantee deterministic accumulation")
    impl = Adapter("metal", _metal) if x.is_mps else Adapter("scatter", _scatter)
    return dispatch("grid_input" if normalized else "splat", impl, x, coords, normalized)


class softsplat_func:
    @staticmethod
    def apply(tenIn, tenFlow):
        return deposit(tenIn, tenFlow)


def softsplat(tenIn, tenFlow, tenMetric, strMode):
    """Reviewed kernel API. Normalize the accumulated weights once per target."""
    mode, _, suffix = strMode.partition("-")
    if mode in ("sum", "avg"):
        if tenMetric is not None or strMode != mode:
            raise Unsupported("Sum and average require no metric or suffix")
        if mode == "sum":
            return deposit(tenIn, tenFlow)
        weights = torch.ones_like(tenIn[:, :1])
    elif (mode in ("linear", "soft") and suffix in ("", "addeps", "zeroeps", "clipeps")
          and not strMode.endswith("-")):
        if (tenMetric is None or tenMetric.shape != tenIn[:, :1].shape or
                tenMetric.device != tenIn.device or tenMetric.dtype != tenIn.dtype):
            raise Unsupported("Expected one FP32 metric per pixel")
        weights = tenMetric.exp() if mode == "soft" else tenMetric
    else:
        raise Unsupported("Unknown splat mode or normalization")
    combined = torch.cat((tenIn*weights, weights), dim=1)
    result = deposit(combined, tenFlow)
    norm = result[:, -1:]
    if suffix == "zeroeps":
        norm = norm.masked_fill(norm == 0, 1)
    elif suffix == "clipeps":
        norm = norm.clamp_min(1e-7)
    else:
        norm = norm + 1e-7
    return result[:, :-1] / norm
