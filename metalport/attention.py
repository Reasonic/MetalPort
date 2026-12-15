"""Dense FlashAttention 2.1+ subset for batch, time, heads, features (BTHD)."""
import torch
from torch.nn import functional as F
from .runtime import Adapter, Unsupported, dispatch


def _sdpa(q, k, v, scale, causal):
    nq, nk = q.shape[1], k.shape[1]
    mask = None
    if causal and nq != nk:
        # FlashAttention aligns to the suffix. SDPA is upper-left by default.
        if nq > 1:
            mask = torch.arange(nk, device=q.device) <= (
                torch.arange(nq, device=q.device)[:, None] + nk - nq)
        causal = False
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=mask, is_causal=causal, scale=scale)
    return out.transpose(1, 2).contiguous()


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                    window_size=(-1, -1), softcap=0.0, alibi_slopes=None,
                    deterministic=False, return_attn_probs=False):
    # deterministic selects the backward algorithm in FlashAttention.
    if (dropout_p != 0 or window_size != (-1, -1) or softcap != 0
            or alibi_slopes is not None or return_attn_probs):
        raise Unsupported("Dense inference only. No local windows, dropout, softcap, ALiBi or weights")
    if (q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or min(q.shape + k.shape) < 1
            or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]
            or q.device.type not in {"cpu", "mps", "cuda"}
            or q.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or any(x.dtype != q.dtype or x.device != q.device for x in (k, v))):
        raise Unsupported("Expected BTHD, equal heads and matching dtype and device")
    if causal and q.shape[1] > k.shape[1]:
        raise Unsupported("Causal queries longer than keys need fully masked row handling")
    return dispatch("flash_attn_func", Adapter("sdpa", _sdpa), q, k, v, softmax_scale, causal)


def flash_attn_qkvpacked_func(qkv, *args, **kwargs):
    if qkv.ndim != 5 or qkv.shape[2] != 3:
        raise Unsupported("Expected [batch, time, 3, heads, features]")
    return flash_attn_func(*qkv.unbind(2), *args, **kwargs)
