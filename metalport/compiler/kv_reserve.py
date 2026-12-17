"""Opt-in, append-only Transformers cache storage for MPS decoding."""

from contextlib import contextmanager
from functools import wraps
from weakref import WeakKeyDictionary, ref

import torch

from .._compiler_state import enabled, reserve_kv
from ..placement import _active, placed_call
from ..runtime import record


def _eligible(layer, k, v):
    old = layer.keys
    if not layer.is_initialized or any(
        type(t) is not torch.Tensor
        or t.is_nested
        or t.layout != torch.strided
        or not t.is_mps
        or t.ndim != 4
        or t.requires_grad
        or t.is_neg()
        or t.device != k.device
        or t.dtype != k.dtype
        for t in (k, v, old, layer.values)
    ):
        return False
    b, h, n, d = old.shape
    return (
        k.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and old.shape == layer.values.shape
        and 1 <= k.size(2) <= 8
        and k.shape == v.shape == (b, h, k.size(2), d)
        and min(b, h, d) > 0
        and n >= 512
        and old.numel() < 2**30
    )


def _append(layer, k, v, entries):
    if not _eligible(layer, k, v):
        return None
    old = (layer.keys, layer.values)
    b, h, n, d = old[0].shape
    # Limit spare capacity to 256 tokens and 4 MiB per layer across K and V.
    step = min(256, (4 << 20) // (2 * b * h * d * k.element_size()))
    chunk = k.size(2)
    if step <= chunk:
        return None
    saved = entries.get(layer)
    if saved is not None:
        refs, length, capacity = saved
        stride = (h * capacity * d, capacity * d, d, 1)
        # Crop, beam reorder, offload and external replacements invalidate
        # ownership. Never infer spare writable storage from shape alone.
        if (
            n != length
            or n + chunk > capacity
            or any(
                r() is not t
                or t.data_ptr() != ptr
                or t.stride() != stride
                or t.storage_offset()
                or t.untyped_storage().nbytes()
                != b * h * capacity * d * t.element_size()
                for (r, ptr), t in zip(refs, old)
            )
        ):
            saved = None
    if saved is not None and {
        k.untyped_storage().data_ptr(),
        v.untyped_storage().data_ptr(),
    }.intersection(t.data_ptr() for t in old):
        # A caller may pass a view into the same allocation. Do not start
        # writing until both sources are independent of the destinations.
        saved = None
    if saved is None:
        capacity = n + step
        pad = k.new_zeros((b, h, step - chunk, d))
        buffers = [torch.cat((t, added, pad), dim=2) for t, added in zip(old, (k, v))]
        views = tuple(buf[:, :, : n + chunk] for buf in buffers)
        record("compiler/kv_reserve")
    else:
        views = tuple(t.as_strided((b, h, n + chunk, d), t.stride()) for t in old)
        for buf, added in zip(views, (k, v)):
            buf[:, :, n:].copy_(added)
        record("compiler/kv_reuse")
    layer.keys, layer.values = views
    entries[layer] = (tuple((ref(t), t.data_ptr()) for t in views), n + chunk, capacity)
    return views


@contextmanager
def install():
    from transformers.cache_utils import DynamicLayer

    original = DynamicLayer.update
    entries = WeakKeyDictionary()

    @wraps(original)
    def update(self, key_states, value_states, cache_kwargs=None):
        state = _active.get()
        if (
            type(self) is DynamicLayer
            and enabled()
            and reserve_kv.get()
            and state
            and state.device == "mps"
            and not state.training
            and not torch.is_grad_enabled()
            and (
                torch.is_inference_mode_enabled() or state.mode.linear_cache is not None
            )
            and not torch.is_autocast_enabled("mps")
        ):
            result = placed_call(_append, self, key_states, value_states, entries)
            if result is not None:
                return result
        return original(self, key_states, value_states, cache_kwargs)

    DynamicLayer.update = update
    try:
        yield
    finally:
        if DynamicLayer.update is update:
            DynamicLayer.update = original
        entries.clear()
