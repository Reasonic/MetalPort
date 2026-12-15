"""Sparse 3D inference. Coordinates live on the CPU, learned features on the chosen device."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .runtime import Adapter, Unsupported, dispatch
from .spatial import _base


def _coordinates(rows):
    a = np.asarray(rows)
    if (a.ndim != 2 or a.shape[1] not in (3, 4) or not len(a)
            or a.dtype.kind not in "iu" or a.min() < -(2**31) or a.max() >= 2**31):
        raise ValueError("Expected nonempty integer XYZ or batch-XYZ coordinates in int32 range")
    return np.ascontiguousarray(a, dtype=np.int64)


def _keys(a):
    return np.ascontiguousarray(a).view(np.dtype((np.void, a.shape[-1]*8))).reshape(a.shape[:-1])


def _bounds(a):
    # Reduce each spatial axis separately to avoid slow row-wise reductions.
    return np.array([col.min() for col in a.T]), np.array([col.max() for col in a.T])


def unique_rows(rows):
    """Sorted unique lattice coordinates and the first original index of each."""
    a = _coordinates(rows)
    lo, hi = _bounds(a)
    extent = hi - lo + 1
    volume = np.prod(extent, dtype=object)
    if volume < 2**62:
        keys = (a-lo) @ np.cumprod([1, *extent[:0:-1]])[::-1]
    else:
        keys = _keys(a)
    if volume <= min(8_000_000, 16*len(a)):
        first = np.full(volume, len(a), dtype=np.int64)
        np.minimum.at(first, keys, np.arange(len(a)))
        keep = first[first < len(a)]
    else:
        _, keep = np.unique(keys, return_index=True)
    return a[keep], keep


def downsample(rows, stride=2):
    a = _coordinates(rows).copy()
    if type(stride) is not int or not 1 <= stride <= 2**31-1:
        raise ValueError("Invalid stride")
    a[:, -3:] //= stride
    return unique_rows(a)[0]


def _lookup(src, centers, offsets, device):
    # A bounded array of row numbers is fast for local scans. The sorted-key
    # path also handles disconnected batches and arbitrarily far apart voxels.
    lo, hi = _bounds(src)
    a, b = (lo, hi) if centers is src else _bounds(centers)
    low = np.minimum(lo, a + offsets.min(0))
    extent = np.maximum(hi, b + offsets.max(0)) - low + 1
    n, k = len(src), len(offsets)
    if np.prod(extent, dtype=object) <= 8_000_000:
        steps = np.cumprod([1, *extent[:0:-1]])[::-1].copy()
        volume = int(np.prod(extent))
        loc = ((src-low) @ steps).astype(np.int32)
        if len(np.unique(loc)) != n:
            raise ValueError("Duplicate input coordinates")
        base = loc if centers is src else ((centers-low) @ steps).astype(np.int32)
        delta = (offsets @ steps).astype(np.int32)
        if device.type == "mps":
            shader = _shader(torch.float32)
            table = torch.full((volume,), n, dtype=torch.int32, device=device)
            result = table.new_empty((len(base), k))
            positions = torch.from_numpy(loc).to(device)
            starts = positions if centers is src else torch.from_numpy(base).to(device)
            shifts = torch.from_numpy(delta).to(device)
            shader.insert_rows(table, positions, threads=n)
            shader.find_rows(result, table, starts, shifts, k, threads=result.numel())
            return result
        index = np.full(volume, n, np.int32)
        index[loc] = np.arange(n, dtype=np.int32)
        return torch.from_numpy(index[base[:, None] + delta]).to(device)
    keys = _keys(src)
    order = np.argsort(keys)
    keys = keys[order]
    if np.any(keys[1:] == keys[:-1]):
        raise ValueError("Duplicate input coordinates")
    result = np.empty((len(centers), k), np.int32)
    step = max(1, 262144 // k)
    for start in range(0, len(centers), step):
        query = _keys(centers[start:start+step, None] + offsets)
        pos = np.minimum(np.searchsorted(keys, query), n-1)
        result[start:start+step] = np.where(keys[pos] == query, order[pos], n)
    return torch.from_numpy(result).to(device)


@dataclass(frozen=True)
class Neighborhood:
    # Construct through neighborhood(). Missing inputs use the sentinel n_in.
    indices: torch.Tensor
    n_in: int

    def to(self, device):
        return Neighborhood(self.indices.to(device), self.n_in)

    def reverse(self):
        """Invert the edges for transpose convolution on the original fine support."""
        if self.indices.device.type == "mps":
            rows = _base(self.indices)
            n, k = rows.shape
            inverse = rows.new_full((self.n_in, k), n)
            _shader(torch.float32).reverse_rows(inverse, rows, self.n_in, k, threads=rows.numel())
            return Neighborhood(inverse, n)
        if self.indices.device.type != "cpu":
            raise ValueError("Reverse the CPU map before transferring it")
        m = self.indices.numpy()
        inverse = np.full((self.n_in, m.shape[1]), len(m), np.int32)
        i, j = np.nonzero(m != self.n_in)
        inverse[m[i, j], j] = i
        return Neighborhood(torch.from_numpy(inverse), len(m))


def neighborhood(rows, size=3, *, stride=1, dilation=1, targets=None, device="cpu"):
    """Find input at target*stride + offset*dilation. X varies fastest.
    Omit targets for stride-one submanifold convolution on the input support.
    """
    if (any(type(v) is not int or v < 1 or v > 2**31-1 for v in (size, stride, dilation))
            or size % 2 == 0 or size > 31):
        raise Unsupported("Expected an odd cube of size 1..31 and positive stride and dilation")
    src = _coordinates(rows)
    if targets is None:
        if stride != 1:
            raise ValueError("Supply downsample(rows, stride) or explicit output coordinates")
        dst = src
    else:
        dst = _coordinates(targets)
        if dst.shape[1] != src.shape[1] or len(unique_rows(dst)[0]) != len(dst):
            raise ValueError("Expected unique targets matching input dimensionality")
    if max(len(src), len(dst)) * size**3 >= 2**31:
        raise Unsupported("Neighborhood exceeds int32 indexing")
    centers = dst
    if stride != 1:
        centers = dst.copy()
        centers[:, -3:] *= stride
    offsets = np.zeros((size**3, src.shape[1]), np.int64)
    offsets[:, -3:] = (np.indices((size,)*3).reshape(3, -1)[::-1].T - size//2) * dilation
    return Neighborhood(_lookup(src, centers, offsets, torch.device(device)), len(src))


def fold_batch_norm(weight, gamma, beta, mean, variance, bias=None, eps=1e-5):
    """Fold eval batch normalization into a kernel with output channels last."""
    scale = gamma * torch.rsqrt(variance + eps)
    return weight * scale, beta + ((0 if bias is None else bias) - mean) * scale


@lru_cache(maxsize=2)
def _shader(dtype):
    t = "half" if dtype == torch.float16 else "float"
    return torch.mps.compile_shader(f"#define T {t}\n#define V {t}4\n" +
                                    Path(__file__).with_suffix(".metal").read_text())


def _apply(x, plan, weight, bias, workspace, metal):
    indices = plan.indices
    n, k = indices.shape
    c, d = x.shape[1], weight.shape[-1]
    block = min(n, workspace // (k*c*x.element_size()))
    if not block:
        raise ValueError("Workspace too small for one patch")
    if metal:
        x, indices = _base(x), _base(indices)
        vector = 4 if c % 4 == 0 else 1
        gather = _shader(x.dtype).gather4 if vector == 4 else _shader(x.dtype).gather1
    else:
        x = torch.cat((x, x.new_zeros((1, c))))
    w = weight.reshape(k*c, d)
    result = x.new_empty((n, d))
    for start in range(0, n, block):
        end = min(start+block, n)
        if metal:
            patches = x.new_empty((end-start, k*c))
            gather(patches, x, indices, start*k, c//vector, plan.n_in,
                   threads=patches.numel()//vector)
        else:
            patches = x.index_select(0, indices[start:end].reshape(-1)).view(end-start, k*c)
        if bias is None:
            torch.mm(patches, w, out=result[start:end])
        else:
            torch.addmm(bias, patches, w, out=result[start:end])
    return result


def _torch(*args):
    return _apply(*args, metal=False)


def _metal(*args):
    return _apply(*args, metal=True)


TORCH = Adapter("torch", _torch)


def sparse_conv3d(x, plan, weight, bias=None, *, workspace=32 << 20):
    """Apply [K,Cin,Cout] weights over a precomputed neighborhood or its reverse."""
    idx = plan.indices
    if (x.ndim != 2 or min(x.shape) < 1 or x.dtype not in (torch.float16, torch.float32)
            or idx.device != x.device or idx.ndim != 2 or min(idx.shape) < 1
            or idx.dtype != torch.int32 or x.shape[0] != plan.n_in
            or weight.ndim != 3 or weight.shape[:2] != (idx.shape[1], x.shape[1])
            or weight.device != x.device or weight.dtype != x.dtype or weight.shape[2] < 1
            or (bias is not None and (bias.shape != (weight.shape[2],)
                or bias.dtype != x.dtype or bias.device != x.device))
            or type(workspace) is not int or workspace <= 0
            or max(x.numel(), idx.numel(), workspace//x.element_size(),
                   weight.numel(), len(idx)*weight.shape[2]) >= 2**31):
        raise Unsupported("Expected matching FP16/FP32 features, neighborhood, kernel and optional bias")
    route = Adapter("metal", _metal) if x.device.type == "mps" else TORCH
    return dispatch("sparse_conv3d", route, x, plan, weight, bias, workspace,
                    output_shape=(len(idx), weight.shape[2]))
