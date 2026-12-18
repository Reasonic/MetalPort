"""Normalize leading attention dimensions at replay and restore the original rank."""

import math
from typing import Optional

import torch
from torch.nn import functional as F

from .ir import require


def normalize(q, k, v, *, gqa=False):
    """Map independent groups to batch. Keep existing heads for rank >= four."""
    require(
        2 <= q.ndim <= 6
        and q.ndim == k.ndim == v.ndim
        and q.size(-1) == k.size(-1)
        and k.size(-2) == v.size(-2),
        "Incompatible attention dimensions",
    )
    prefix = (
        torch.broadcast_shapes(*(t.shape[:-3] for t in (q, k, v)))
        if q.ndim >= 4
        else torch.broadcast_shapes(*(t.shape[:-2] for t in (q, k, v)))
    )
    heads = 1
    if q.ndim >= 4:
        h, g, r = (t.size(-3) for t in (q, k, v))
        if gqa:
            require(g == r and g > 0 and h % g == 0, "Invalid grouped heads")
            heads = h
        else:
            heads = max(h, g, r)
            require(all(i in (1, heads) for i in (h, g, r)), "Heads cannot broadcast")
    b = math.prod(prefix)

    def pack(t):
        count = t.size(-3) if gqa and t.ndim >= 4 else heads
        target = (
            (*prefix, count, *t.shape[-2:]) if t.ndim >= 4 else (*prefix, *t.shape[-2:])
        )
        require(0 < math.prod(target) < 2**31, "Oversized attention batch")
        return t.expand(target).reshape(b, count, *t.shape[-2:])

    output = (*prefix, *((heads,) if q.ndim >= 4 else ()), q.size(-2), v.size(-1))
    return (pack(q), pack(k), pack(v)), output


def operand(x, shape):
    """Map a broadcast mask or bias to the same normalized leading dimensions."""
    require(
        x.ndim <= len(shape) and torch.broadcast_shapes(x.shape, shape) == shape,
        "Invalid broadcast score operand",
    )
    x = x.reshape((1,) * (len(shape) - x.ndim) + tuple(x.shape))
    if len(shape) <= 3:
        return x.reshape(-1, 1, *x.shape[-2:])
    if len(shape) == 4 or math.prod(x.shape[:-3]) == 1:
        return x.reshape(-1, *x.shape[-3:])
    target = (*shape[:-3], *x.shape[-3:])
    require(math.prod(target) < 2**31, "Oversized broadcast score operand")
    return x.expand(target).reshape(-1, *x.shape[-3:])


# The MPS fake implementation in some torch builds specializes lengths or
# fails for rank-five SDPA. Keep this call opaque until concrete replay.
@torch.library.custom_op("metalport::symbolic_sdpa", mutates_args=())
def symbolic_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    is_causal: bool,
    scale: Optional[float],
    enable_gqa: bool,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


@symbolic_sdpa.register_fake
def _shape(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa):
    require(2 <= query.ndim <= 6 and query.ndim == key.ndim == value.ndim)
    if enable_gqa:
        require(query.ndim >= 4)
        prefix = (
            *torch.broadcast_shapes(query.shape[:-3], key.shape[:-3], value.shape[:-3]),
            query.size(-3),
        )
    else:
        prefix = torch.broadcast_shapes(
            query.shape[:-2], key.shape[:-2], value.shape[:-2]
        )
    return query.new_empty((*prefix, query.size(-2), value.size(-1)))


def _symbolic(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    # Even a rank-four MPS fake kernel can specialize a prompt to at most
    # nine queries. Defer the algorithm choice until sizes are concrete.
    require(dropout_p == 0 and type(is_causal) is bool and type(enable_gqa) is bool)
    return symbolic_sdpa(
        query, key, value, attn_mask, float(dropout_p), is_causal, scale, enable_gqa
    )


def _take(input, indices, dim=None, *, out=None):
    # The 2.14 take_along_dim meta path can specialize the source length.
    # Broadcast the non-indexed axes explicitly, keeping both extents live.
    require(out is None and indices.dtype == torch.int64)
    if dim is None:
        return input.flatten().gather(0, indices.flatten())
    require(
        type(dim) is int
        and indices.ndim == input.ndim
        and -input.ndim <= dim < input.ndim
    )
    dim %= input.ndim
    axes = list(input.shape)
    axes[dim] = 1
    shape = list(torch.broadcast_shapes(tuple(axes), indices.shape))
    idx = indices.expand(shape)
    shape[dim] = input.size(dim)
    return input.expand(shape).gather(dim, idx)


class ExportRouting(torch.overrides.TorchFunctionMode):
    def __init__(self, fuse):
        super().__init__()
        self.fuse = fuse

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if self.fuse and (
            func is torch.take_along_dim or func is torch.Tensor.take_along_dim
        ):
            return _take(*args, **(kwargs or {}))
        if func is F.scaled_dot_product_attention:
            return _symbolic(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))
