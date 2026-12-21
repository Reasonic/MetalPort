"""Exact compact storage for versioned FP32 inference weights on MPS."""

from functools import lru_cache
from pathlib import Path
from weakref import ref

import torch
from .runtime import record


@lru_cache(maxsize=8)
def _library(biased, batch):
    source = Path(__file__).with_suffix(".metal").read_text()
    return torch.mps.compile_shader(
        f"#define BATCH {batch}\n#define WITH_BIAS {int(biased)}\n" + source
    )


def _project(x, packed, weight, bias, group=128):
    rows, width = weight.shape
    y = x.new_empty((*x.shape[:-1], rows))
    lib = _library(bias is not None, x.numel() // width)
    # Without bias the shader omits the read. Supply an existing buffer.
    args = (x, y, x if bias is None else bias, width // 4, rows)
    if packed.dtype == torch.uint8:
        lib.compact_linear(
            packed,
            weight,
            *args,
            weight.numel() // 4,
            threads=rows * 32,
            group_size=group,
        )
    else:
        lib.packed_linear(packed, *args, threads=rows * 32, group_size=group)
    return y


@lru_cache(maxsize=1)
def _supported():
    """Exercise the shader, including SIMD reduction, before allocating a cache."""
    try:
        if not (
            torch.backends.mps.is_available()
            and hasattr(torch.mps, "compile_shader")
            and hasattr(torch.mps, "recommended_max_memory")
        ):
            return False
        with torch.inference_mode():
            # Exactly representable signed dot products with a distinct offset per row.
            a = torch.arange(128, dtype=torch.float32, device="cpu")
            w = ((a[:, None] + a[None, :]) % 13 - 6).to("mps")
            x = ((a % 7) - 3).to("mps")
            flags = w.new_zeros(1, dtype=torch.int32)
            packed = torch.empty_like(w, dtype=torch.bfloat16)
            _library(False, 1).pack_exact(
                w, packed, flags, 0, threads=w.numel() // 4, group_size=128
            )
            y = _project(x, packed, w, None)
            return flags.item() == 0 and torch.equal(y.cpu(), w.cpu() @ x.cpu())
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _reuse(x, packed, weight, bias):
    # --pack-linear explicitly requests lossless packed weights. Vary only the
    # number of whole SIMD groups per threadgroup, never the reduction order.
    from .autotune import mps_ready, select, torch_exact

    group = 128
    if mps_ready():
        sig = (
            str(packed.dtype),
            *weight.shape,
            x.numel() // weight.size(1),
            bias is not None,
        )
        runs = {
            g: lambda g=g: _project(x, packed, weight, bias, g) for g in (128, 64, 256)
        }
        group = select("packed_threads", sig, runs, torch.mps.synchronize, torch_exact)
    return _project(x, packed, weight, bias, group)


_BATCH = 256


class LinearCache:
    """Reusable packed weights for one immutable inference model, on one thread.

    Pass this instance to metalport.enable(pack_linear=cache) for more than one
    session. Ordinary in-place PyTorch mutations invalidate a copy. Do not use
    .data or external buffer writes, which bypass PyTorch's version tracking.
    """

    def __init__(self, *, compact=True):
        if type(compact) is not bool:
            raise TypeError("Expected a Boolean compact storage option")
        self.compact = compact
        self._retry = set()
        self.entries = {}
        self._pending = {}
        self._flags = None
        self._used = 0
        self.nbytes = 0
        self.enabled = _supported()
        self.limit = (
            min(2 << 30, torch.mps.recommended_max_memory() // 6) if self.enabled else 0
        )

    def clear(self):
        self._pending.clear()
        self._flags = None
        self._used = 0
        self._retry.clear()
        self.entries.clear()
        self.nbytes = 0

    def finish_checks(self):
        """Resolve outstanding device checks before reusing any candidate."""
        if self._pending:
            # Read all decisions in one synchronization. Keep candidates
            # separate from approved entries until this read succeeds.
            flags = self._flags.cpu().tolist()
            record("linear/check_batch")
            for key, (slot, packed) in self._pending.items():
                owner, signature, _ = self.entries[key]
                status = flags[slot]
                if status & 3:
                    self.nbytes -= packed.nbytes
                    record(
                        "linear/inexact_weight"
                        if status & 1
                        else "linear/reduction_mismatch"
                    )
                elif (status >> 2) * 128 > packed.nbytes // 6:
                    # More than one in 128 float4 loads would touch the FP32
                    # source. Try a fully checked BF16 copy on the next call.
                    self.nbytes -= packed.nbytes
                    self._retry.add(key)
                    record("linear/wide_retry")
                else:
                    self.entries[key] = (owner, signature, packed)
                    record("linear/prepared")
            self._pending.clear()
        self._flags = None
        self._used = 0

    def _remove(self, key):
        self._retry.discard(key)
        pending = self._pending.pop(key, None)
        if pending is not None:
            self.nbytes -= pending[1].nbytes
        entry = self.entries.pop(key, None)
        if entry is not None and entry[2] is not None:
            self.nbytes -= entry[2].nbytes

    def linear(self, x, weight, bias=None):
        minimum = 1 << 16 if self.compact and bias is not None else 1 << 19
        if (
            not self.enabled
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
            or not minimum <= weight.numel() < (1 << 30)
            or weight.shape[0] % 128
            or weight.shape[1] % 128
            or x.size(-1) != weight.shape[1]
            or x.storage_offset() % 4
            or weight.storage_offset()
            or not weight.is_contiguous()
            or not x.is_contiguous()
        ):
            return None

        batch = x.numel() // weight.size(1)
        if batch != 1 and (not self.compact or batch not in (2, 4, 8)):
            return None
        if bias is not None and (
            not self.compact
            or type(bias) is not torch.nn.Parameter
            or bias.layout != torch.strided
            or bias.is_nested
            or bias.is_neg()
            or bias.device != x.device
            or bias.dtype != torch.float32
            or bias.shape != (weight.size(0),)
            or not bias.is_contiguous()
            or bias.storage_offset()
        ):
            return None
        key = id(weight)
        signature = (
            weight._version,
            weight.data_ptr(),
            weight.shape,
            bias is not None,
            batch,
        )
        compact = self.compact
        cached = self.entries.get(key)
        if cached is not None:
            owner, saved, packed = cached
            if owner() is weight and saved == signature:
                if packed is None and key in self._pending:
                    self.finish_checks()
                    packed = self.entries[key][2]
                if packed is not None:
                    record("linear/packed")
                    return _reuse(x, packed, weight, bias)
                if key not in self._retry:
                    return None
                compact = False
                self._retry.remove(key)
            else:
                # Keep one validated variant per parameter. A short prompt
                # may give way to decode, but it must not evict a warm
                # single-vector copy on every request.
                if batch != 1 and owner() is weight and saved[:3] == signature[:3]:
                    return None
                self._remove(key)
                record("linear/invalidated")

        size = weight.numel() * (3 if compact else 4) // 2
        if self._used == _BATCH or (self._pending and self.nbytes + size > self.limit):
            self.finish_checks()
        if self.nbytes + size > self.limit:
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
        try:
            library = _library(bias is not None, batch)
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            record("linear/unsupported_variant")
            return None
        if self._flags is None:
            self._flags = weight.new_zeros(_BATCH, dtype=torch.int32)
        slot = self._used
        self._used += 1
        vectors = weight.numel() // 4
        if compact:
            packed = weight.new_empty(size, dtype=torch.uint8)
            library.pack_compact(
                weight,
                packed,
                self._flags,
                slot,
                vectors,
                threads=vectors,
                group_size=128,
            )
        else:
            packed = torch.empty_like(weight, dtype=torch.bfloat16)
            library.pack_exact(
                weight, packed, self._flags, slot, threads=vectors, group_size=128
            )
        expected = torch.nn.functional.linear(x, weight, bias)
        result = _project(x, packed, weight, bias)
        library.verify_projection(
            expected,
            result,
            self._flags,
            slot,
            threads=expected.numel(),
            group_size=128,
        )
        self._pending[key] = (slot, packed)
        self.nbytes += packed.nbytes
        return expected
