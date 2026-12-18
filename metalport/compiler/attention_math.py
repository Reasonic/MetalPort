"""Bounded differentiable attention on MPS with PyTorch dropout semantics."""

import math
import torch
from .ir import require
from ..runtime import record


def enabled():
    from ..placement import _active
    from .._compiler_state import enabled as compiling

    state = _active.get()
    return bool(
        compiling()
        and state
        and state.training
        and state.device == "mps"
        and getattr(state, "attention_math", False)
    )


def attention(
    q,
    k,
    v,
    mask=None,
    dropout=0.0,
    causal=False,
    scale=None,
    *,
    suffix=False,
    window=(-1, -1),
    cap=0.0,
    slopes=None,
    score_mod=None,
    blocks=None,
    stats=False,
):
    """BHMD layout. FlashAttention aligns to the suffix, SDPA to the upper left."""
    require(
        enabled()
        and all(x.is_mps and x.ndim == 4 and x.dtype == q.dtype for x in (q, k, v))
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not torch.is_autocast_enabled("mps")
        and type(dropout) in (int, float)
        and 0 <= dropout < 1
        and type(causal) is bool,
        "Invalid differentiable attention options",
    )
    batch, heads, m, d = q.shape
    n, groups = k.size(2), k.size(1)
    require(
        k.shape[:3] == v.shape[:3]
        and min(batch, heads, m, d, n, groups, v.size(-1)) > 0
        and k.size(0) == batch
        and k.size(-1) == d
        and heads % groups == 0
        and batch * heads * m * n <= (2**24 if dropout else 2**25)
        and batch * heads * n * (d + v.size(-1)) <= 2**26,
        "Differentiable attention size limit",
    )
    factor = d**-0.5 if scale is None else scale
    require(type(factor) in (float, int) and math.isfinite(factor))
    if groups != heads:
        k, v = [x.repeat_interleave(heads // groups, 1) for x in (k, v)]
    if (
        m > 1
        and batch * heads * m * n > 2**24
        and mask is None
        and not causal
        and window == (-1, -1)
        and slopes is None
        and not cap
        and score_mod is None
        and blocks is None
        and not stats
    ):
        # Bound the largest temporary without changing the dropout stream.
        return torch.cat(
            [attention(part, k, v, scale=scale) for part in q.chunk(2, 2)], 2
        )
    # Split the scale between the operands as in PyTorch math SDPA.
    scale_root = math.sqrt(abs(factor))
    logits = (q.float() * math.copysign(scale_root, factor)) @ (
        k.float() * scale_root
    ).transpose(-1, -2)
    if score_mod is not None or blocks is not None:
        indices = [
            torch.arange(size, device=q.device, dtype=torch.int32).reshape(
                [size if i == axis else 1 for i in range(4)]
            )
            for axis, size in enumerate(logits.shape)
        ]
        if score_mod is not None:
            scores = score_mod(logits, *indices)
            require(
                isinstance(scores, torch.Tensor)
                and scores.device == q.device
                and scores.dtype == logits.dtype
                and scores.shape == logits.shape,
                "Score modifier must preserve the score tensor",
            )
            logits = scores
        if blocks is not None:
            block, data = blocks
            qr, kr = block.BLOCK_SIZE
            tag = data.view(*block.kv_num_blocks.shape, -1)
            tag = tag.index_select(2, indices[2].flatten() // qr).index_select(
                3, indices[3].flatten() // kr
            )
            visible = block.mask_mod(*indices)
            require(
                isinstance(visible, torch.Tensor)
                and visible.device == q.device
                and visible.dtype == torch.bool
                and torch.broadcast_shapes(logits.shape, visible.shape) == logits.shape,
                "Expected a broadcastable boolean block predicate",
            )
            logits = logits.masked_fill(
                ~((tag == 2) | ((tag == 1) & visible)), -torch.inf
            )
    if cap:
        logits = cap * torch.tanh(logits / cap)
    if causal or window != (-1, -1) or slopes is not None:
        i = torch.arange(m, device=q.device, dtype=torch.int32)[:, None]
        j = torch.arange(n, device=q.device, dtype=torch.int32)
        delta = j - i - (n - m if suffix else 0)
        left, right = window
        if slopes is not None:
            logits = logits - slopes[..., None, None] * delta.abs()
        if left >= 0:
            logits = logits.masked_fill(delta < -left, -torch.inf)
        if causal or right >= 0:
            logits = logits.masked_fill(delta > (0 if causal else right), -torch.inf)
    if mask is not None:
        require(
            mask.device == q.device
            and mask.dtype in (torch.bool, torch.float32, q.dtype)
            and torch.broadcast_shapes(logits.shape, mask.shape) == logits.shape
        )
        logits = (
            logits.masked_fill(~mask, -torch.inf)
            if mask.dtype == torch.bool
            else logits + mask.float()
        )
    # Avoid NaNs in both derivatives for fully masked rows.
    empty = torch.isneginf(logits).all(-1, keepdim=True)
    safe = logits.masked_fill(empty, 0.0)
    p = safe.softmax(-1).masked_fill(empty, 0.0)
    if dropout:
        p = torch.nn.functional.dropout(p, p=dropout, training=True)
        record("compiler/attention_dropout")
    record("compiler/attention_math")
    value = (p @ v.float()).to(q.dtype)
    if stats:
        lse = torch.logsumexp(safe, dim=-1).masked_fill(empty.squeeze(-1), -torch.inf)
        return value, lse, logits.amax(-1)
    return value
