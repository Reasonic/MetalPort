"""Inference adapter for FlashAttention's rotary module on dense QKV tensors."""

import math

import torch

from .cache_pages import disjoint_planes, rotate, writable
from .runtime import Unsupported, record


class RotaryEmbedding(torch.nn.Module):
    def __init__(
        self,
        dim,
        base=10000.0,
        interleaved=False,
        scale_base=None,
        pos_idx_in_fp32=True,
        device=None,
    ):
        super().__init__()
        if (
            type(dim) is not int
            or not 0 < dim <= 512
            or dim % 16
            or type(interleaved) is not bool
            or type(base) not in (int, float)
            or not math.isfinite(base)
            or base <= 0
            or scale_base is not None
            or pos_idx_in_fp32 is not True
        ):
            raise Unsupported(
                "Expected standard FP32 positions and a rotary width divisible by 16"
            )
        self.dim = dim
        self.base = base
        self.interleaved = interleaved
        self._cos_cached = self._sin_cached = None
        self._seq_len_cached = 0
        self.register_buffer("inv_freq", self._frequencies(device), persistent=False)

    def _frequencies(self, device):
        return 1.0 / (
            self.base
            ** (
                torch.arange(0, self.dim, 2, dtype=torch.float32, device=device)
                / self.dim
            )
        )

    def _update_cos_sin_cache(self, seqlen, device=None, dtype=None):
        device = torch.device(device) if device is not None else self.inv_freq.device
        dtype = dtype or self.inv_freq.dtype
        if (
            type(seqlen) is not int
            or not 0 < seqlen
            or seqlen * self.dim > 2**27
            or dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            raise Unsupported("Invalid rotary cache dimensions or precision")
        cached = self._cos_cached
        if (
            cached is None
            or cached.device != device
            or cached.dtype != dtype
            or seqlen > len(cached)
        ):
            # Recompute from the base if the module was moved through meta or cast.
            freqs = torch.outer(
                torch.arange(seqlen, device=device, dtype=torch.float32),
                self._frequencies(device),
            )
            self._cos_cached = freqs.cos().to(dtype)
            self._sin_cached = freqs.sin().to(dtype)
            self._seq_len_cached = seqlen

    def forward(self, qkv, kv=None, seqlen_offset=0, max_seqlen=None):
        if torch.is_grad_enabled() or not writable(qkv) or not qkv.numel():
            raise Unsupported("Expected writable inference QKV")
        if kv is None:
            if qkv.ndim != 5 or qkv.shape[2] != 3:
                raise Unsupported("Expected packed QKV")
            q, k, _ = qkv.unbind(2)
        else:
            if (
                qkv.ndim != 4
                or kv.ndim != 5
                or kv.shape[2] != 2
                or not writable(kv)
                or qkv.device != kv.device
                or qkv.dtype != kv.dtype
                or qkv.shape[:2] != kv.shape[:2]
                or qkv.size(-1) != kv.size(-1)
                or not kv.numel()
            ):
                raise Unsupported("Expected compatible Q and packed KV")
            q = qkv
            k, v = kv.unbind(2)
            if q.untyped_storage().data_ptr() == kv.untyped_storage().data_ptr():
                if not disjoint_planes(q, k) or not disjoint_planes(q, v):
                    raise Unsupported("Overlapping Q and KV")
        if type(seqlen_offset) is not int or seqlen_offset < 0:
            raise Unsupported("Expected a nonnegative scalar rotary offset")
        length = seqlen_offset + q.size(1)
        if max_seqlen is not None and (
            type(max_seqlen) is not int or length > max_seqlen
        ):
            raise Unsupported("Insufficient rotary cache")
        self._update_cos_sin_cache(max_seqlen or length, q.device, q.dtype)
        a, b = rotate(
            q,
            k,
            self._cos_cached,
            self._sin_cached,
            [seqlen_offset] * len(q),
            self.interleaved,
            True,
        )
        q.copy_(a)
        k.copy_(b)
        record("flash_rotary/dense")
        return qkv if kv is None else (qkv, kv)
