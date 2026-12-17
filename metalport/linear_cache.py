"""Exact BF16 storage for versioned FP32 inference weights on MPS."""

from functools import lru_cache
from pathlib import Path
from weakref import ref

import torch
from .runtime import record


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


def _project(x, packed):
    rows, width = packed.shape
    y = x.new_empty((*x.shape[:-1], rows))
    _library().packed_linear(
        packed, x, y, width // 4, threads=rows * 32, group_size=128
    )
    return y


def _supported():
    return (
        torch.backends.mps.is_available()
        and torch.__version__.split("+")[0] == "2.9.1"
        and hasattr(torch.backends.mps, "get_name")
        and torch.backends.mps.get_name() == "Apple M5"
    )


def _same_bits(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


class LinearCache:
    """Reusable packed weights for one immutable inference model, on one thread.

    Pass this instance to metalport.enable(pack_linear=cache) for more than one
    session. Ordinary in-place PyTorch mutations invalidate a copy. Do not use
    .data or external buffer writes, which bypass PyTorch's version tracking.
    """

    def __init__(self):
        self.entries = {}
        self.nbytes = 0
        self.enabled = _supported()
        self.limit = (
            min(2 << 30, torch.mps.recommended_max_memory() // 6) if self.enabled else 0
        )

    def clear(self):
        self.entries.clear()
        self.nbytes = 0

    def _remove(self, key):
        entry = self.entries.pop(key, None)
        if entry is not None and entry[2] is not None:
            self.nbytes -= entry[2].nbytes

    def linear(self, x, weight, bias=None):
        if (
            not self.enabled
            or bias is not None
            or type(x) is not torch.Tensor
            or type(weight) is not torch.nn.Parameter
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("mps")
            or weight.is_inference()
            or not weight.is_mps
            or x.device != weight.device
            or weight.dtype != torch.float32
            or x.dtype != torch.float32
            or weight.layout != torch.strided
            or x.layout != torch.strided
            or x.is_nested
            or weight.is_nested
            or x.is_neg()
            or weight.is_neg()
            or weight.ndim != 2
            or x.ndim not in (1, 2, 3)
            or not (1 << 19) <= weight.numel() < (1 << 30)
            or weight.shape[0] % 128
            or weight.shape[1] % 128
            or x.numel() != weight.shape[1]
            or x.size(-1) != weight.shape[1]
            or x.storage_offset()
            or weight.storage_offset()
            or not weight.is_contiguous()
            or not x.is_contiguous()
        ):
            return None

        key = id(weight)
        signature = (weight._version, weight.data_ptr(), weight.shape)
        cached = self.entries.get(key)
        if cached is not None:
            owner, saved, packed = cached
            if owner() is weight and saved == signature:
                if packed is None:
                    return None
                record("linear/packed")
                return _project(x, packed)
            self._remove(key)
            record("linear/invalidated")

        if self.nbytes + 2 * weight.numel() > self.limit:
            return None

        # Check both storage and the first reduction before selecting this
        # path. Keep a negative result for this parameter version as well.
        weak_self = ref(self)

        def discard(owner):
            cache = weak_self()
            if (
                cache is not None
                and key in cache.entries
                and cache.entries[key][0] is owner
            ):
                cache._remove(key)

        owner = ref(weight, discard)
        self.entries[key] = (owner, signature, None)
        packed = torch.empty_like(weight, dtype=torch.bfloat16)
        invalid = weight.new_zeros(1, dtype=torch.int32)
        _library().pack_exact(
            weight, packed, invalid, threads=weight.numel() // 4, group_size=128
        )
        if invalid.item():
            record("linear/inexact_weight")
            return None
        expected = torch.nn.functional.linear(x, weight)
        result = _project(x, packed)
        if not _same_bits(expected, result) or not bool(result.isfinite().all()):
            record("linear/reduction_mismatch")
            return expected
        self.entries[key] = (owner, signature, packed)
        self.nbytes += packed.nbytes
        record("linear/prepared")
        return expected
