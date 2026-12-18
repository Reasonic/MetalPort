"""Use a model's own SDPA mask builder and route only its attention calls."""

from functools import wraps
from types import MethodType
from weakref import ref
import torch
from .ir import require
from ..runtime import record


def lower(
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
    from . import attention_math
    from .hf_backend import _kernel

    require((enable_gqa or query.size(1) == key.size(1)) and type(is_causal) is bool)
    if attention_math.enabled():
        return attention_math.attention(
            query, key, value, attn_mask, dropout_p, is_causal, scale
        )
    require(dropout_p == 0, "Enable attention_math for training with dropout")
    return _kernel(is_causal, 0)(query, key, value, mask=attn_mask, scale=scale)


class Route(torch.overrides.TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.nn.functional.scaled_dot_product_attention:
            from ..placement import placed_call

            def run():
                return lower(*args, **(kwargs or {}))

            out = placed_call(run)
            record("compiler/hf_sdpa")
            return out
        return func(*args, **(kwargs or {}))


def attach(cleanup, model, state):
    """Only affect an instance explicitly constructed with the CUDA backend request."""
    from ..placement import _active

    fn = model.forward
    if getattr(fn, "_mp_sdpa", False):
        return
    require(getattr(fn, "__self__", None) is model, "Expected bound model forward")
    original = fn.__func__

    @wraps(original)
    def forward(self, *args, **kwargs):
        if _active.get() is not state:
            return original(self, *args, **kwargs)
        with Route():
            return original(self, *args, **kwargs)

    forward._mp_sdpa = True
    previous = original if "forward" in vars(model) else None
    model.forward = MethodType(forward, model)
    instance = ref(model)

    def restore():
        live = instance()
        if (
            live is not None
            and getattr(vars(live).get("forward"), "__func__", None) is forward
        ):
            if previous is not None:
                live.forward = MethodType(previous, live)
            else:
                del live.forward

    cleanup.callback(restore)


def install(stack, cls):
    """Transformers 5 uses a different registry. Opt in per compatibility scope."""
    from os import getenv
    from ..placement import _active
    from .._compiler_state import enabled
    from . import attention_math

    if getenv("METALPORT_HF_SDPA") != "1" and not attention_math.enabled():
        return
    original = cls._check_and_adjust_attn_implementation
    state = _active.get()

    @wraps(original)
    def choose(self, attn_implementation, *args, **kwargs):
        if (
            enabled()
            and state
            and state is _active.get()
            and state.device == "mps"
            and attn_implementation == "flash_attention_2"
            and getattr(self, "_supports_sdpa", False)
        ):
            attach(stack, self, state)
            return original(self, "sdpa", *args, **kwargs)
        return original(self, attn_implementation, *args, **kwargs)

    def restore():
        if cls._check_and_adjust_attn_implementation is choose:
            cls._check_and_adjust_attn_implementation = original

    cls._check_and_adjust_attn_implementation = choose
    stack.callback(restore)
