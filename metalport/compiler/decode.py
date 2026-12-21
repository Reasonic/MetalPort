"""Scoped fusion of equivalent Transformers inference functions with device-local verification."""

from functools import lru_cache, wraps
from inspect import (
    CO_ASYNC_GENERATOR,
    CO_COROUTINE,
    CO_GENERATOR,
    CO_VARARGS,
    CO_VARKEYWORDS,
)
import sys
from types import FunctionType

import torch

from .._compiler_state import enabled
from ..placement import _active, placed_call
from ..runtime import record


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader("""
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
kernel void rotate(device const float *q, device const float *k,
                   device const float *cosine, device const float *sine,
                   device float *qo, device float *ko, constant uint &count,
                   constant uint &width, uint i [[thread_position_in_grid]]) {
    auto x = i < count ? q : k;
    auto out = i < count ? qo : ko;
    uint j = i < count ? i : i-count;
    uint col = j % width, gap = width / 2;
    float other = col < gap ? -x[j+gap] : x[j-gap];
    out[j] = x[j]*cosine[col] + other*sine[col];
}
kernel void normalize(device const float *x, device const float *variance,
                      device const float *w, device float *out,
                      constant uint &width, constant float &eps,
                      uint i [[thread_position_in_grid]]) {
    // The native MPS rsqrt here rounds the square root before dividing.
    float inverse = 1.f / precise::sqrt(variance[i/width] + eps);
    out[i] = w[i%width] * (x[i]*inverse);
}
""")


def _plain(x):
    return (
        type(x) in (torch.Tensor, torch.nn.Parameter)
        and x.is_mps
        and x.dtype == torch.float32
        and x.layout == torch.strided
        and not x.is_nested
        and not x.is_neg()
        and x.is_contiguous()
        and not x.storage_offset()
        and 0 < x.numel() < 2**29
    )


def _rotate(q, k, c, s, *, tune=False):
    if not (
        _plain(q)
        and _plain(k)
        and _plain(c)
        and _plain(s)
        and q.ndim == k.ndim == 4
        and q.shape[0] == k.shape[0] == 1
        and q.shape[2] == k.shape[2] == 1
        and q.shape[3] == k.shape[3]
        and c.shape == s.shape == (1, 1, q.shape[3])
        and q.shape[3] % 2 == 0
    ):
        return None
    if tune:
        from ..autotune import mps_ready, select, torch_exact

        runs = {
            "torch": lambda: _rotary(q, k, c, s),
            "metal": lambda: _rotate(q, k, c, s),
        }

        def exact(a, b):
            return len(a) == len(b) == 2 and all(
                torch_exact(x, y) for x, y in zip(a, b)
            )

        if (
            not mps_ready()
            or select(
                "decode_rotary",
                (q.size(1), k.size(1), q.size(3)),
                runs,
                torch.mps.synchronize,
                exact,
            )
            != "metal"
        ):
            return None
    qo, ko = torch.empty_like(q), torch.empty_like(k)
    _library().rotate(
        q,
        k,
        c,
        s,
        qo,
        ko,
        q.numel(),
        q.size(3),
        threads=q.numel() + k.numel(),
        group_size=128,
    )
    if tune:
        record("compiler/decode_rotary")
    return qo, ko


def _normalize(x, w, eps, *, tune=False):
    if not (
        _plain(x)
        and _plain(w)
        and x.ndim in (3, 4)
        and x.shape[0] == 1
        and (x.shape[1] == 1 or (x.ndim == 4 and x.shape[2] == 1))
        and w.shape == (x.size(-1),)
        and type(eps) is float
        and 1e-12 <= eps <= 1e-2
    ):
        return None
    if tune:
        from ..autotune import mps_ready, select, torch_exact

        runs = {
            "torch": lambda: w
            * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)),
            "metal": lambda: _normalize(x, w, eps),
        }
        if (
            not mps_ready()
            or select(
                "decode_norm",
                (tuple(x.shape), eps),
                runs,
                torch.mps.synchronize,
                torch_exact,
            )
            != "metal"
        ):
            return None
    # Keep PyTorch's reduction order. Only fuse the four operations after it.
    variance = x.pow(2).mean(-1, keepdim=True)
    y = torch.empty_like(x)
    _library().normalize(
        x, variance, w, y, x.size(-1), eps, threads=x.numel(), group_size=128
    )
    if tune:
        record("compiler/decode_norm")
    return y


def _eligible():
    state = _active.get()
    return (
        state
        and enabled()
        and state.mode.linear_cache is not None
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("mps")
    )


def _same(fn, ref):
    # Match the complete computation and calling convention, independent of
    # model and class names. Ignore source locations, annotations and docstrings.
    if (
        type(fn) is not FunctionType
        or fn.__closure__
        or fn.__kwdefaults__
        or any(type(v) not in (int, type(None)) for v in fn.__defaults__ or ())
        or fn.__defaults__ != ref.__defaults__
    ):
        return False
    a, b = fn.__code__, ref.__code__
    flags = (
        CO_ASYNC_GENERATOR | CO_COROUTINE | CO_GENERATOR | CO_VARARGS | CO_VARKEYWORDS
    )
    return (
        a.co_code == b.co_code
        and a.co_flags & flags == b.co_flags & flags
        and a.co_consts[1:] == b.co_consts[1:]
        and a.co_names == b.co_names
        and a.co_varnames == b.co_varnames
        and a.co_argcount == b.co_argcount
        and a.co_kwonlyargcount == b.co_kwonlyargcount
        and a.co_posonlyargcount == b.co_posonlyargcount
        and a.co_exceptiontable == b.co_exceptiontable
    )


# Reference expressions for the guarded rewrites. Never run in place of a caller.
def rotate_half(x):
    """Split the feature axis into two equal contiguous halves."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _rotary(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def _rms(self, hidden_states):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    return self.weight * hidden_states.to(input_dtype)


def _tuned_norm(x, w, eps):
    return _normalize(x, w, eps, tune=True)


def _tuned_rotate(q, k, c, s):
    return _rotate(q, k, c, s, tune=True)


def _wrap_norm(original):
    @wraps(original)
    def norm(self, hidden_states):
        if (
            _eligible()
            and not self.training
            and original.__globals__.get("torch") is torch
        ):
            result = placed_call(
                _tuned_norm, hidden_states, self.weight, self.variance_epsilon
            )
            if result is not None:
                return result
        return original(self, hidden_states)

    return norm


def _wrap_rope(original, half):
    @wraps(original)
    def rotary(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        if (
            _eligible()
            and type(unsqueeze_dim) is int
            and unsqueeze_dim == 1
            and original.__globals__.get("rotate_half") is half
            and half.__globals__.get("torch") is torch
        ):
            result = placed_call(_tuned_rotate, q, k, cos, sin)
            if result is not None:
                return result
        return original(q, k, cos, sin, position_ids, unsqueeze_dim)

    return rotary


def _replace(stack, obj, name, old, new):
    def restore():
        if vars(obj).get(name) is new:
            setattr(obj, name, old)

    setattr(obj, name, new)
    stack.callback(restore)


def attach(stack, name):
    mod = sys.modules.get(name)
    if (
        mod is None
        or not name.startswith("transformers.models.")
        or ".modeling_" not in name
    ):
        return
    namespace = vars(mod)
    op, half = namespace.get("apply_rotary_pos_emb"), namespace.get("rotate_half")
    if _same(op, _rotary) and _same(half, rotate_half):
        _replace(stack, mod, "apply_rotary_pos_emb", op, _wrap_rope(op, half))
    for cls in tuple(namespace.values()):
        if (
            isinstance(cls, type)
            and cls.__module__ == name
            and issubclass(cls, torch.nn.Module)
        ):
            original = vars(cls).get("forward")
            if _same(original, _rms):
                _replace(stack, cls, "forward", original, _wrap_norm(original))
