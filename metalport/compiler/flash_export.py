"""Keep FlashAttention as a symbolic operator until its MPS shape is known."""

from typing import Optional

import torch

from ..runtime import check_inference, record
from ..infer_paged import dense_decode
from .ir import require


@torch.library.custom_op("metalport::flash_inference", mutates_args=())
def flash_inference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    scale: Optional[float],
    left: int,
    right: int,
    cap: float,
    slopes: Optional[torch.Tensor],
) -> torch.Tensor:
    from ..attention import _heads, _options
    from .attention import _physical_plan
    from ..spatial import _base

    check_inference("exported FlashAttention", q)
    _heads(q, k, v)
    _options(q, 0.0, scale, (left, right), cap, slopes, False, q.size(0))
    require(
        q.is_mps
        and not torch.is_autocast_enabled("mps")
        and (slopes is None or slopes.ndim == 1 and not slopes.is_neg()),
        "Expected MPS inference and optional per-head slopes",
    )
    source, _ = _physical_plan(
        causal, (left, right), cap, q.size(2) if slopes is not None else 0
    )
    buffers = () if slopes is None else (_base(slopes),)
    result = dense_decode(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        None,
        scale,
        modifier="#define MP_SUFFIX_QUERY 1\n" + source,
        buffers=buffers,
    )
    require(result is not None, "Unsupported exported FlashAttention geometry")
    record("compiler/fused_region")
    return result.transpose(1, 2).contiguous()


@flash_inference.register_fake
def _shape(q, k, v, causal, scale, left, right, cap, slopes):
    return q.new_empty(q.shape)
