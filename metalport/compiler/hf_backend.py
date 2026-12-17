"""Scoped Transformers integration for unpadded FlashAttention 2 inference."""

from contextlib import contextmanager, ExitStack
from functools import lru_cache, wraps
from importlib.machinery import SourceFileLoader
import sys
from .._compiler_state import enabled, transformers_fp32
from ..runtime import record
from .ir import require

MODULE = "transformers.modeling_utils"
KEY = "metalport_compiled_attention"


@lru_cache(maxsize=32)
def _kernel(causal, offset):
    from .attention import compile_attention

    def visible(b, h, q, k):
        return k <= q + offset

    return compile_attention(mask_mod=visible if causal else None)


def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    import torch
    from ..placement import _active

    state = _active.get()
    require(
        enabled()
        and state
        and state.device == "mps"
        and not module.training
        and not torch.is_grad_enabled()
        and attention_mask is None
        and dropout == 0
        and not kwargs.get("output_attentions")
        and all(
            v is None
            or k
            in ("position_ids", "use_cache", "cache_position", "output_attentions", "is_causal")
            for k, v in kwargs.items()
        ),
        "Expected unpadded FlashAttention inference without extra modifiers",
    )
    require(
        not getattr(module, "sliding_window", None) and not getattr(module, "softcap", None),
        "Windowed and capped attention require an explicit modifier",
    )
    causal = kwargs.get("is_causal", getattr(module, "is_causal", None))
    require(type(causal) is bool and key.size(-2) >= query.size(-2))
    op = _kernel(causal, key.size(-2) - query.size(-2))
    out = op(query.contiguous(), key.contiguous(), value.contiguous(), scale=scaling)
    record("compiler/hf_attention")
    return out.transpose(1, 2).contiguous(), None


@contextmanager
def install(module):
    from ..placement import _active
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as masks

    cls = module.PreTrainedModel
    original = cls._check_and_adjust_attn_implementation
    get_dtype = module._get_dtype

    @wraps(get_dtype)
    def precision(model, dtype, checkpoint_files, config, *args, **kwargs):
        import torch

        state = _active.get()
        if (
            transformers_fp32.get()
            and state
            and state.device == "mps"
            and not state.training
            and getattr(config, "_attn_implementation", None) == "flash_attention_2"
            and getattr(model, "_supports_flash_attn", False)
            and not getattr(config, "quantization_config", None)
            and dtype in ("float16", "bfloat16", torch.float16, torch.bfloat16)
        ):
            dtype = torch.float32
            record("compiler/hf_promote_fp32")
        return get_dtype(model, dtype, checkpoint_files, config, *args, **kwargs)

    @wraps(original)
    def choose(self, attn_implementation, *args, **kwargs):
        state = _active.get()
        if (
            enabled()
            and state
            and state.device == "mps"
            and not state.training
            and attn_implementation == "flash_attention_2"
            and self._supports_flash_attn
        ):
            return KEY
        return original(self, attn_implementation, *args, **kwargs)

    with ExitStack() as cleanup:
        for registry, fn in [
            (module.ALL_ATTENTION_FUNCTIONS, attention),
            (masks, masks["flash_attention_2"]),
        ]:
            require(KEY not in registry, "Attention backend name already in use")
            registry.register(KEY, fn)
            cleanup.callback(registry._global_mapping.pop, KEY, None)
        if transformers_fp32.get():
            module._get_dtype = precision
        cls._check_and_adjust_attn_implementation = choose
        try:
            yield
        finally:
            if module._get_dtype is precision:
                module._get_dtype = get_dtype
            if cls._check_and_adjust_attn_implementation is choose:
                cls._check_and_adjust_attn_implementation = original


def attach(stack, module):
    # Other versions retain their original dispatcher.
    if getattr(sys.modules.get("transformers"), "__version__", "").startswith("4.57.") and hasattr(
        module, "PreTrainedModel"
    ):
        stack.enter_context(install(module))


class Loader(SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        stack = self.stack
        del self.stack
        attach(stack, module)
