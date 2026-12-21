"""Stable top-k routing with masked log normalizers and attention gradients."""

from functools import lru_cache
import torch
from .graph_ops import require


def ranked_scores(scores, visible, k):
    """Return indices, selected probabilities and log mass. Invalid IDs are -1."""
    require(
        scores.is_mps
        and scores.dtype == torch.float32
        and scores.ndim >= 1
        and visible.is_mps
        and visible.dtype == torch.bool
        and type(k) is int
        and 0 <= k <= scores.size(-1)
    )
    mask = visible.expand_as(scores)
    require(bool((~mask | torch.isfinite(scores)).all()), "Nonfinite active score")
    # Stable ranking breaks ties by lower original key position.
    masked = scores.masked_fill(~mask, -torch.inf)
    ids = torch.argsort(masked, dim=-1, descending=True, stable=True)[..., :k]
    values = masked.gather(-1, ids)
    valid = values.isfinite()
    if not k:
        return ids, values, values.new_full(scores.shape[:-1], -torch.inf)
    safe = values.masked_fill(~valid.any(-1, keepdim=True), 0)
    probs = safe.softmax(-1).masked_fill(~valid, 0)
    return ids.masked_fill(~valid, -1), probs, values.logsumexp(-1)


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader("""
    #include <metal_stdlib>
    using namespace metal;
    kernel void soft_grad(device const float* p, device const float* g,device float* y,
          constant uint& width, uint row [[threadgroup_position_in_grid]],
          uint lane [[thread_index_in_simdgroup]]) {
        uint start=row*width;
        float acc=0;
        for(uint i=lane;i<width;i+=32) acc+=p[start+i]*g[start+i];
        float z=simd_sum(acc);
        for(uint i=lane;i<width;i+=32)y[start+i]=p[start+i]*(g[start+i]-z);
    }
    """)


class _Grad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, g):
        ctx.save_for_backward(p, g)
        out = torch.empty_like(p)
        width = p.size(-1)
        grad = g.contiguous()
        if grad.storage_offset():
            grad = grad.clone()
        _library().soft_grad(
            p, grad, out, width, threads=32 * (p.numel() // width), group_size=32
        )
        return out

    @staticmethod
    def backward(ctx, h):
        p, g = ctx.saved_tensors
        hp = (h * p).sum(-1, keepdim=True)
        return h * (g - (p * g).sum(-1, keepdim=True)) - g * hp, p * (h - hp)


class _Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        p = x.softmax(-1)
        ctx.save_for_backward(p)
        return p

    @staticmethod
    def backward(ctx, g):
        (p,) = ctx.saved_tensors
        return _Grad.apply(p, g)


def training_attention(q, k, v, *, dropout=0.0, generator=None):
    """Dense FP32 attention with a fused Metal softmax gradient and double backward."""
    require(
        all(t.is_mps and t.dtype == torch.float32 and t.ndim == 4 for t in (q, k, v))
        and not torch.is_autocast_enabled("mps")
    )
    require(
        q.shape[:2] == k.shape[:2] == v.shape[:2]
        and q.size(-1) == k.size(-1) > 0
        and k.size(-2) == v.size(-2) > 0
        and q.numel() > 0
        and 0 <= dropout < 1
    )
    require(
        q.size(0) * q.size(1) * q.size(2) * k.size(2) <= 2**22,
        "Score buffer exceeds 16 MiB",
    )
    scores = (q @ k.transpose(-1, -2)) * q.size(-1) ** -0.5
    p = _Softmax.apply(scores)
    if dropout:
        require(
            isinstance(generator, torch.Generator) and generator.device.type == "mps",
            "Use an explicit MPS generator",
        )
        p = (
            p
            * (torch.rand(p.shape, device=p.device, generator=generator) >= dropout)
            / (1 - dropout)
        )
    return p @ v
