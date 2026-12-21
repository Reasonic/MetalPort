"""Local MPS decompositions for registered geometric extension operators.

The upstream libraries register their ordinary schemas at import. Dispatch
is scoped to MetalPort's dynamic placement mode, never process-wide.
"""

import math
import torch
from .runtime import Unsupported, record


def _check(ok):
    if not ok:
        raise Unsupported("Unsupported geometry operator inputs")


def _basis(p, sizes, opened, degree):
    _check(
        p.ndim == 2
        and p.dtype == torch.float32
        and type(degree) is int
        and 1 <= degree <= 3
        and sizes.dtype == torch.int64
        and opened.dtype == torch.uint8
        and sizes.shape == opened.shape == (p.size(1),)
        and 1 <= p.size(1) <= 6
        and ((p >= 0) & (p <= 1)).all().item()
    )
    widths = sizes.tolist()
    flags = opened.tolist()
    _check(
        all(f in (0, 1) and w > f * degree for w, f in zip(widths, flags))
        and math.prod(widths) < 2**24
    )
    count = (degree + 1) ** p.size(1)
    _check(p.size(0) * count <= 2**22)
    terms = torch.arange(count, device=p.device, dtype=torch.int32)
    index = 0
    weight = 1
    stride = 1
    for d, (width, flag) in enumerate(zip(widths, flags)):
        value = p[:, d, None] * (width - flag * degree)
        whole = value.floor()
        v = value - whole
        w = 1 - v
        if degree == 1:
            pieces = [w, v]
        elif degree == 2:
            pieces = [0.5 * w * w, 0.5 + v * w, 0.5 * v * v]
        else:
            pieces = [
                w**3 / 6,
                (4 - 6 * v * v + 3 * v**3) / 6,
                (4 - 6 * w * w + 3 * w**3) / 6,
                v**3 / 6,
            ]
        slot = terms % (degree + 1)
        weight = weight * torch.cat(pieces, 1)[:, slot.long()]
        index = index + ((whole.int() + slot) % width) * stride
        stride *= width
        terms = terms // (degree + 1)
    return weight, index.long()


def _weight(x, w, basis, index):
    _check(
        x.ndim == basis.ndim == 2
        and w.ndim == 3
        and x.size(0) == basis.size(0)
        and index.shape == basis.shape
        and index.dtype == torch.long
        and x.size(1) == w.size(1)
        and x.dtype == w.dtype == basis.dtype == torch.float32
        and 0 < w.size(0) < 2**24
        and ((index >= 0) & (index < w.size(0))).all().item()
    )
    width = basis.size(1) * w.size(1) * w.size(2)
    _check(0 < width <= 2**22)
    # Bound the gathered weights even when the edge set is large.
    result = []
    for lo in range(0, x.size(0), 2**22 // width):
        sl = slice(lo, lo + 2**22 // width)
        coeff = x[sl, None, :, None] * basis[sl, :, None, None]
        result.append((w[index[sl]] * coeff).sum((1, 2)))
    return torch.cat(result) if result else x.new_empty((0, w.size(2)))


def _grid(pos, size, start, end):
    _check(
        pos.ndim == 2
        and pos.size(0) > 0
        and pos.size(1) > 0
        and size.shape == (pos.size(1),)
        and pos.dtype == size.dtype == torch.float32
        and (size > 0).all().item()
    )
    start = pos.amin(0) if start is None else start
    end = pos.amax(0) if end is None else end
    _check(
        start.shape == end.shape == size.shape
        and start.dtype == end.dtype == pos.dtype
        and ((pos >= start) & (pos <= end)).all().item()
    )
    widths = ((end - start) / size).trunc() + 1
    _check(torch.isfinite(widths).all().item() and math.prod(widths.tolist()) < 2**31)
    bins = ((pos - start) / size).trunc().long()
    result = bins[:, 0]
    stride = 1
    for i, width in enumerate(widths.tolist()[:-1], 1):
        stride *= int(width)
        result = result + stride * bins[:, i]
    return result


def _radius(x, y, px, py, r, limit, workers, ignore):
    _check(
        x.ndim == y.ndim == 2
        and x.size(1) == y.size(1) > 0
        and x.dtype == y.dtype == torch.float32
        and type(r) in (int, float)
        and math.isfinite(r)
        and r >= 0
        and type(limit) is int
        and limit > 0
        and type(ignore) is bool
        and (px is None) == (py is None)
    )

    def bounds(ptr, n):
        if ptr is None:
            return [0, n]
        _check(ptr.ndim == 1 and ptr.dtype == torch.long and ptr.numel() > 1)
        values = ptr.tolist()
        _check(values[0] == 0 and values[-1] == n and values == sorted(values))
        return values

    a, b = bounds(px, len(x)), bounds(py, len(y))
    _check(len(a) == len(b))
    edges = []
    for i in range(len(a) - 1):
        keys = x[a[i] : a[i + 1]]
        if not len(keys):
            continue
        _check(len(keys) <= 2**20)
        rows = max(1, 2**20 // len(keys))
        for start in range(b[i], b[i + 1], rows):
            queries = y[start : min(start + rows, b[i + 1])]
            dist = 0
            for dim in range(x.size(1)):
                dist = dist + (queries[:, dim, None] - keys[:, dim]).square()
            valid = dist < r * r
            if ignore:
                valid &= (
                    torch.arange(len(queries), device=x.device)[:, None] + start
                    != torch.arange(len(keys), device=x.device) + a[i]
                )
            if limit < len(keys):
                valid &= valid.int().cumsum(1, dtype=torch.int32) <= limit
            row, col = valid.nonzero(as_tuple=True)
            edges.append(torch.stack((row + start, col + a[i])))
    return torch.cat(edges, 1) if edges else x.new_empty((2, 0), dtype=torch.int64)


_RULES = {
    "torch_spline_conv.spline_basis": (_basis, "Tensor,Tensor,Tensor,int", 2),
    "torch_spline_conv.spline_weighting": (_weight, "Tensor,Tensor,Tensor,Tensor", 1),
    "torch_cluster.grid": (_grid, "Tensor,Tensor,Tensor?,Tensor?", 1),
    "torch_cluster.radius": (
        _radius,
        "Tensor,Tensor,Tensor?,Tensor?,float,int,int,bool",
        1,
    ),
}


def dispatch(op, args, kwargs):
    rule = _RULES.get(str(op))
    if not rule or not any(isinstance(t, torch.Tensor) and t.is_mps for t in args):
        return NotImplemented
    fn, signature, n = rule
    schema = op.default._schema
    _check(
        not kwargs
        and len(args) == len(schema.arguments)
        and ",".join(str(t.type) for t in schema.arguments).replace(
            "Optional[Tensor]", "Tensor?"
        )
        == signature
        and len(schema.returns) == n
        and all(str(t.type) == "Tensor" and not t.alias_info for t in schema.returns)
        and all(not t.alias_info for t in schema.arguments)
        and all(t.is_mps for t in args if isinstance(t, torch.Tensor))
    )
    result = fn(*args)
    record("geometry/" + str(op))
    return result
