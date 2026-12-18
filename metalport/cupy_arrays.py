"""Resident operations around CuPy kernels, with explicit dtype and layout limits."""

import operator

import numpy as np
import torch

from .runtime import Unsupported

WORDS = {torch.uint32: torch.int32, torch.uint64: torch.int64}


def storage(dtype, value):
    if dtype not in WORDS:
        return dtype, value
    # Some MPS arithmetic kernels do not accept wide unsigned storage.
    # Upload the identical two's-complement bit pattern via a signed view.
    bits = 32 if dtype == torch.uint32 else 64
    return WORDS[dtype], value if value < 2 ** (bits - 1) else value - 2**bits


def axes(ndim, axis):
    if axis is None:
        return tuple(range(ndim))
    items = axis if type(axis) is tuple else (axis,)
    if not items or not all(type(i) is int and -ndim <= i < ndim for i in items):
        raise Unsupported("Invalid reduction or transpose dimensions")
    result = tuple(i % ndim for i in items)
    if len(set(result)) != len(result):
        raise Unsupported("Repeated dimensions")
    return result


def transpose(a, axes_=None):
    from .cupy_ops import _tensor, ndarray

    x = _tensor(a)
    dims = axes(x.ndim, axes_) if axes_ is not None else tuple(reversed(range(x.ndim)))
    if len(dims) != x.ndim:
        raise Unsupported("Expected a full permutation")
    return ndarray(x.permute(dims))


def expand_dims(a, axis):
    from .cupy_ops import _tensor, ndarray

    x = _tensor(a)
    dims = axes(x.ndim + (len(axis) if type(axis) is tuple else 1), axis)
    for d in sorted(dims):
        x = x.unsqueeze(d)
    return ndarray(x)


def numeric(a):
    from .cupy_ops import _tensor

    x = _tensor(a)
    if x.dtype not in (torch.float16, torch.float32):
        raise Unsupported("Expected FP16 or FP32 input")
    return x


def scalar(value, dtype):
    if type(value) not in (float, int, bool) and not isinstance(
        value, (np.integer, np.floating, np.bool_)
    ):
        raise Unsupported("Expected a real scalar")
    try:
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            if not info.min <= value <= info.max:
                raise Unsupported("Integer fill out of range")
        return np.asarray(value, dtype=dtype).item()
    except (ValueError, OverflowError, TypeError) as exc:
        raise Unsupported("Unsupported scalar conversion") from exc


def binary(a, b, fn):
    from .cupy_ops import _tensor, ndarray

    if isinstance(a, ndarray) and isinstance(b, ndarray):
        x, y = _tensor(a), _tensor(b)
        if x.dtype != y.dtype or x.dtype == torch.bool or x.dtype in WORDS:
            raise Unsupported("Mixed dtype promotion is unavailable")
        if fn == operator.truediv and not x.is_floating_point():
            raise Unsupported("Integer division would require promotion")
    else:
        owner = a if isinstance(a, ndarray) else b
        other = b if a is owner else a
        x = numeric(owner)
        if type(other) not in (float, int) and type(other) != owner.dtype.type:
            raise Unsupported("Mixed scalar promotion is unavailable")
        y = scalar(other, owner.dtype)
        if a is not owner:
            x, y = y, x
    return ndarray(fn(x, y))


def full(shape, fill_value, dtype=None, order="C"):
    from .cupy_ops import _device, _dtype, ndarray

    if order != "C":
        raise Unsupported("Only C order is available")
    if dtype is None:
        dtype = np.asarray(fill_value).dtype
    kind = _dtype(dtype)
    value = scalar(fill_value, np.dtype(dtype))
    if type(shape) is int:
        shape = (shape,)
    signed, value = storage(kind, value)
    return ndarray(torch.full(shape, value, dtype=signed, device=_device()).view(kind))


def full_like(a, fill_value, dtype=None):
    from .cupy_ops import _dtype, _tensor, ndarray

    x = _tensor(a)
    dtype = a.dtype if dtype is None else np.dtype(dtype)
    kind = _dtype(dtype)
    signed, value = storage(kind, scalar(fill_value, dtype))
    return ndarray(torch.full_like(x, value, dtype=signed).view(kind))


def clip(a, a_min, a_max, out=None):
    from .cupy_ops import _tensor, ndarray

    x = _tensor(a)
    if (
        x.dtype == torch.bool
        or x.dtype in WORDS
        or out is not None
        and out is not a
        or a_min is a_max is None
    ):
        raise Unsupported("Expected scalar clip bounds and no separate output")
    lo, hi = (None if v is None else scalar(v, a.dtype) for v in (a_min, a_max))
    if not x.is_floating_point() and any(
        isinstance(v, (float, np.floating)) for v in (a_min, a_max)
    ):
        raise Unsupported("Clipping integers by floats requires promotion")
    y = torch.clamp(x, min=lo, max=hi)
    if out is a:
        x.copy_(y)
        return a
    return ndarray(y)


def pad(array, pad_width, mode="constant", **kwargs):
    """Apply integer widths using indices generated on the same device."""
    from .cupy_ops import _tensor, ndarray

    x = _tensor(array)
    if (
        x.dtype in WORDS
        or not 1 <= x.ndim <= 6
        or mode not in ("constant", "reflect", "symmetric", "edge", "wrap")
    ):
        raise Unsupported("Unsupported padding mode or rank")
    widths = np.asarray(pad_width)
    if widths.dtype.kind not in "iu" or np.any(widths < 0) or np.any(widths > 2**24):
        raise Unsupported("Expected bounded, nonnegative integer pad widths")
    try:
        pairs = np.broadcast_to(widths, (x.ndim, 2)).tolist()
    except ValueError as exc:
        raise Unsupported("Invalid pad widths") from exc
    if mode == "constant":
        value = scalar(kwargs.pop("constant_values", 0), array.dtype)
    if kwargs:
        raise Unsupported("Unsupported pad options")
    if mode == "constant":
        return ndarray(
            torch.nn.functional.pad(
                x, tuple(v for pair in reversed(pairs) for v in pair), value=value
            )
        )
    out = x
    for dim, (left, right) in enumerate(pairs):
        if not left + right:
            continue
        n = x.size(dim)
        if not n:
            raise Unsupported("Cannot extend an empty axis")
        idx = torch.arange(-left, n + right, dtype=torch.int32, device=x.device)
        if mode == "edge" or n == 1:
            idx = idx.clamp(0, n - 1)
        elif mode == "wrap":
            idx = idx.remainder(n)
        else:
            period = 2 * (n - (mode == "reflect"))
            idx = idx.remainder(period)
            idx = torch.minimum(idx, period - idx - int(mode == "symmetric"))
        out = out.index_select(dim, idx)
    return ndarray(out if out is not x else x.clone())


def reduction(kind, a, axis, dtype, out, keepdims):
    from .cupy_ops import _dtype, _tensor, ndarray

    x = _tensor(a)
    dims = axes(x.ndim, axis)
    if out is not None or type(keepdims) is not bool:
        raise Unsupported("Expected a new output and boolean keepdims")
    options = dict(dim=dims, keepdim=keepdims)
    if kind == "sum" and (
        dtype is None
        and (x.dtype in WORDS or x.dtype == torch.uint8)
        or dtype is not None
        and _dtype(dtype) == torch.uint64
    ):
        if x.dtype not in WORDS and x.dtype != torch.uint8:
            raise Unsupported("Expected unsigned source for unsigned sum")
        # Unsigned addition is identical modulo 2^64. Zero extend uint32.
        values = (
            x.view(torch.int64)
            if x.dtype == torch.uint64
            else x.view(torch.int32).long() & 0xFFFFFFFF
            if x.dtype == torch.uint32
            else x.long()
        )
        return ndarray(values.sum(**options).view(torch.uint64))
    if x.dtype in WORDS:
        raise Unsupported("Expected signed or floating point reductions")
    if kind in ("min", "max"):
        return ndarray((torch.amin if kind == "min" else torch.amax)(x, **options))
    if dtype is None and not x.is_floating_point() and kind == "mean":
        raise Unsupported("A floating result type is required for integer means")
    target = (
        _dtype(dtype)
        if dtype is not None
        else x.dtype
        if x.is_floating_point()
        else torch.int64
    )
    if target not in (torch.float32, torch.float16, torch.int64, torch.int32):
        raise Unsupported("Unsupported accumulator dtype")
    if kind == "mean" and target not in (torch.float16, torch.float32):
        raise Unsupported("Expected floating point accumulator")
    compute = torch.float32 if target == torch.float16 else target
    result = (torch.sum if kind == "sum" else torch.mean)(x, dtype=compute, **options)
    return ndarray(result.to(target))


def where(condition, x, y):
    from .cupy_ops import _tensor, ndarray

    pred = _tensor(condition)
    if (
        pred.dtype != torch.bool
        or not isinstance(x, ndarray)
        and not isinstance(y, ndarray)
    ):
        raise Unsupported("Expected a boolean mask and a resident array")
    left = _tensor(x) if isinstance(x, ndarray) else scalar(x, y.dtype)
    right = _tensor(y) if isinstance(y, ndarray) else scalar(y, x.dtype)
    if isinstance(x, ndarray) and isinstance(y, ndarray) and x.dtype != y.dtype:
        raise Unsupported("Matching dtypes required")
    owner = x if isinstance(x, ndarray) else y
    if (
        _tensor(owner).dtype in WORDS
        or (not isinstance(x, ndarray) or not isinstance(y, ndarray))
        and not _tensor(owner).is_floating_point()
    ):
        raise Unsupported("Unsupported where dtype promotion")
    return ndarray(torch.where(pred, left, right))


def gather(a, keys):
    """One integer vector indexing rows. Reject out-of-range values before dispatch."""
    from .cupy_ops import _tensor, asarray, ndarray

    x = _tensor(a)
    if (
        not x.ndim
        or len(keys) > x.ndim
        or any(type(k) is not slice or k != slice(None) for k in keys[1:])
    ):
        raise Unsupported("Only outer-axis integer gathers are supported")
    ids = _tensor(asarray(keys[0]))
    if ids.ndim != 1 or ids.dtype not in (torch.uint32, torch.int32, torch.int64):
        raise Unsupported("Expected an integer index vector")
    if ids.dtype == torch.uint32:
        ids = ids.view(torch.int32).long() & 0xFFFFFFFF
    if ids.numel() and ((ids < -x.size(0)) | (ids >= x.size(0))).any().item():
        raise Unsupported("Row index out of range")
    ids = torch.where(ids < 0, ids + x.size(0), ids)
    if x.dtype in WORDS:
        return ndarray(x.view(WORDS[x.dtype]).index_select(0, ids).view(x.dtype))
    return ndarray(x.index_select(0, ids))
