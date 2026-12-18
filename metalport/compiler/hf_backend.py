"""Scoped Transformers integration for FlashAttention 2 and FlexAttention."""

from contextlib import contextmanager, ExitStack
from functools import lru_cache, wraps
from importlib.machinery import SourceFileLoader
import sys
from .._compiler_state import enabled, transformers_fp32, reserve_kv
from ..runtime import record
from .ir import require

MODULE = "transformers.modeling_utils"
KEY = "metalport_compiled_attention"
FLEX = "metalport_flex_attention"


@lru_cache(maxsize=32)
def _kernel(causal, offset, cap=None):
    from .attention import _compile

    def visible(b, h, q, k):
        return k <= q + offset

    def soften(s, b, h, q, k):
        import torch

        return cap * torch.tanh(s / cap)

    return _compile(
        soften if cap is not None else None,
        visible if causal else None,
        post_bias=cap is not None,
    )


def attention(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs
):
    import torch
    from ..placement import _active

    from . import hf_masks

    state = _active.get()
    require(
        enabled()
        and state
        and state.device == "mps"
        and (state.training or (not module.training and not torch.is_grad_enabled()))
        and dropout == 0
        and not kwargs.get("output_attentions")
        and (
            kwargs.get("output_router_logits") is None
            or kwargs["output_router_logits"] is False
        )
        and all(
            v is None
            or k
            in (
                "position_ids",
                "use_cache",
                "cache_position",
                "output_attentions",
                "is_causal",
                "softcap",
                "sliding_window",
                "s_aux",
                "output_router_logits",
            )
            for k, v in kwargs.items()
        ),
        "Expected FlashAttention inference without extra modifiers",
    )
    window, cap, sink = hf_masks.modifiers(module, kwargs, query)
    pattern = attention_mask if isinstance(attention_mask, hf_masks.Pattern) else None
    if pattern is not None:
        attention_mask = pattern.padding
    causal = kwargs.get("is_causal", getattr(module, "is_causal", None))
    require(type(causal) is bool and key.size(-2) >= query.size(-2))
    mask = None
    if type(attention_mask) is torch.Tensor and attention_mask.ndim == 4:
        # Some decoder families build the complete causal bias themselves.
        # Preserve prefix visibility, including any explicit noncausal entries.
        require(attention_mask.size(-1) in (key.size(-2), key.size(-2) + 1))
        record("compiler/hf_complete_bias")
        return flex(
            module,
            query,
            key,
            value,
            attention_mask[..., : key.size(-2)],
            dropout=dropout,
            scaling=scaling,
            **kwargs,
        )
    if attention_mask is not None:
        require(
            type(attention_mask) is torch.Tensor
            and attention_mask.device == query.device
            and attention_mask.dtype == torch.bool
            and attention_mask.layout == torch.strided
            and attention_mask.shape == (query.size(0), key.size(-2)),
            "Expected a boolean [batch, keys] padding mask",
        )
        mask = attention_mask[:, None, None, :]
        # Some causal decoders turn is_causal off when they receive a mask,
        # expecting it to carry the causal triangle. FA2 supplies padding only.
        if getattr(attention_mask, "_metalport_causal", False):
            causal = True
    from ..placement import placed_call

    if pattern is not None or window or cap or sink is not None or query.size(2) > 4096:
        out = placed_call(
            hf_masks.run,
            query,
            key,
            value,
            mask,
            scaling,
            causal,
            pattern,
            window,
            cap,
            sink,
        )
    else:
        out = placed_call(_run, query, key, value, mask, scaling, causal)
    record("compiler/hf_attention")
    return out.transpose(1, 2).contiguous(), None


def _run(query, key, value, mask, scaling, causal):
    import torch

    length = query.size(-2)
    if causal and length >= 128 and mask is None and not torch.is_grad_enabled():
        from ..tiled import preferred
        from ..runtime import check_inference

        if not any(t.requires_grad for t in (query, key, value)):
            check_inference("compiled attention", query)
            out = preferred(query, key, value, scale=scaling, window=(-1, 0))
            if out is not None:
                record("compiler/tiled_prefill")
                return out
    # The final query can attend to every non-padding key. Reuse one
    # specialization across decode steps instead of compiling each offset.
    op = (
        _kernel(True, key.size(-2) - length)
        if causal and length > 1
        else _kernel(False, 0)
    )
    # A transposed or interleaved cache usually has dense feature vectors.
    # Preserve that storage. Only pack genuinely strided features.
    key = key if key.stride(-1) == 1 else key.contiguous()
    value = value if value.stride(-1) == 1 else value.contiguous()
    fused_padding = (
        mask is not None and key.size(-2) <= 128 and not torch.is_grad_enabled()
    )
    out = op(query, key, value, scale=scaling, mask=mask, suffix_padding=fused_padding)
    if mask is not None:
        if not fused_padding:
            out = out.masked_fill(~mask[..., -length:].transpose(-1, -2), 0)
        record("compiler/hf_padding")
    return out


def flex(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs
):
    """Use the model's complete additive mask including dynamic per-head bias."""
    import torch
    from ..placement import _active, placed_call

    state = _active.get()
    require(
        enabled()
        and state
        and state.device == "mps"
        and (state.training or (not module.training and not torch.is_grad_enabled()))
        and dropout == 0
        and not kwargs.get("output_attentions")
        and all(
            v is None
            or k
            in (
                "position_ids",
                "use_cache",
                "cache_position",
                "output_attentions",
                "is_causal",
                "sliding_window",
                "softcap",
            )
            or (k in ("output_router_logits", "output_hidden_states") and v is False)
            for k, v in kwargs.items()
        ),
        "Unsupported FlexAttention modifiers",
    )
    require(
        type(attention_mask) is torch.Tensor
        and attention_mask.ndim == 4
        and attention_mask.shape[-2:] == (query.size(-2), key.size(-2))
        and attention_mask.device == query.device
        and attention_mask.dtype
        in (torch.bool, torch.float16, torch.float32, torch.bfloat16),
        "Expected complete four-dimensional visibility or additive bias",
    )
    # This mask already includes causal constraints. Suffix padding and
    # reapplying a causal triangle would change custom prefix visibility.
    require(
        all(
            type(t) is torch.Tensor
            and t.is_mps
            and t.ndim == 4
            and t.dtype == query.dtype
            for t in (query, key, value)
        )
        and attention_mask.shape[0] in (1, query.size(0))
        and attention_mask.shape[1] in (1, query.size(1))
        and query.size(0) == key.size(0)
        and key.shape[:3] == value.shape[:3]
        and query.size(-1) == key.size(-1)
        and not torch.is_autocast_enabled("mps"),
        "Incompatible FlexAttention inputs",
    )

    window = kwargs.get("sliding_window")
    if window is not None:
        require(
            type(window) is int
            and 0 < window <= 2**24
            and kwargs.get("is_causal", True) is True
            and getattr(module, "is_causal", True) is True
            and key.size(2) >= query.size(2)
            and attention_mask.numel() <= 2**24,
            "Expected bounded causal sliding attention",
        )
        # The current query chunk is the suffix of the logical K/V sequence,
        # including after the Transformers cache evicts its oldest entries.
        # Restrict the existing mask without dropping padding or head bias.
        qlen, klen = query.size(2), key.size(2)
        cols = torch.arange(klen, device=query.device)
        rows = cols[-qlen:, None]
        hidden = (cols > rows) | (cols <= rows - min(window, klen))
        if attention_mask.dtype == torch.bool:
            attention_mask = attention_mask & ~hidden
        else:
            attention_mask = attention_mask.masked_fill(hidden, float("-inf"))
        record("compiler/hf_flex_window")

    cap = kwargs.get("softcap")
    if cap is not None:
        require(
            type(cap) in (float, int) and 1e-30 <= cap <= 3.4e38,
            "Invalid attention softcap",
        )
        cap = float(cap)
        record("compiler/hf_flex_softcap")

    def run():
        # With large cancelling QK terms even small changes in the reduction
        # order affect logits. Preserve ATen FP32 ordering for ordinary MHA
        # with bounded score storage. Never expand grouped key/value heads.
        if (
            not torch.is_grad_enabled()
            and query.dtype == attention_mask.dtype == torch.float32
            and query.size(1) == key.size(1)
            and query.size(0) * query.size(1) * query.size(2) * key.size(2) <= 2**20
        ):
            factor = query.size(-1) ** -0.5 if scaling is None else scaling
            require(type(factor) in (float, int) and -3.4e38 <= factor <= 3.4e38)
            scores = (query @ key.transpose(-1, -2)) * factor
            if cap is not None:
                scores = cap * torch.tanh(scores / cap)
            scores = scores + attention_mask
            record("compiler/hf_flex_fp32")
            return scores.softmax(-1) @ value
        return _kernel(False, 0, cap)(
            query, key, value, mask=attention_mask, scale=scaling
        )

    out = placed_call(run)
    record("compiler/hf_flex")
    return out.transpose(1, 2).contiguous(), None


def packed_encoder(
    module,
    qkv,
    attention_mask,
    sliding_window_mask,
    position_ids,
    local_attention,
    bs,
    dim,
    **kwargs,
):
    """Lower Transformers' packed rotary encoder ABI, retaining its two mask layouts."""
    import torch
    from ..placement import _active, placed_call

    state = _active.get()
    require(
        enabled()
        and state
        and state.device == "mps"
        and (state.training or (not module.training and not torch.is_grad_enabled()))
        and (not module.training or module.attention_dropout == 0)
        and not kwargs.get("output_attentions")
        and qkv.ndim == 5
        and qkv.shape[0] == bs
        and qkv.size(2) == 3
        and qkv.size(3) * qkv.size(4) == dim
        and qkv.size(4) % 2 == 0,
        "Expected packed rotary encoder inference",
    )
    mask = attention_mask if local_attention == (-1, -1) else sliding_window_mask
    require(mask is None or (mask.ndim == 4 and mask.size(-1) == qkv.size(1)))
    cos, sin = module.rotary_emb(qkv, position_ids=position_ids)

    def rotate(x):
        a, b = x.chunk(2, dim=-1)
        return x * cos[:, None] + torch.cat((-b, a), dim=-1) * sin[:, None]

    def run():
        q, k, v = qkv.transpose(3, 1).unbind(2)
        return _kernel(False, 0)(rotate(q), rotate(k), v, mask=mask)

    out = placed_call(run)
    record(
        "compiler/hf_rotary_global"
        if local_attention == (-1, -1)
        else "compiler/hf_rotary_local"
    )
    return (out.transpose(1, 2).reshape(bs, -1, dim),)


@contextmanager
def install(module):
    from ..placement import _active
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as masks

    from transformers.masking_utils import causal_mask_function

    flash_mask = masks["flash_attention_2"]

    def flex_mask(batch_size, cache_position, kv_length, *args, **kwargs):
        require(
            batch_size * cache_position.numel() * kv_length <= 2**24,
            "Dense FlexAttention mask exceeds 16M elements",
        )
        return masks["eager"](batch_size, cache_position, kv_length, *args, **kwargs)

    @wraps(flash_mask)
    def padding(*args, **kwargs):
        factory = (
            args[4]
            if len(args) > 4
            else kwargs.get("mask_function", causal_mask_function)
        )
        result = flash_mask(*args, **kwargs)
        if factory is not causal_mask_function:
            from .hf_masks import Pattern

            positions = args[1] if len(args) > 1 else kwargs["cache_position"]
            length = args[2] if len(args) > 2 else kwargs["kv_length"]
            offset = args[3] if len(args) > 3 else kwargs.get("kv_offset", 0)
            return Pattern(factory, positions, offset, length, result)
        if result is not None:
            # Retain the factory's causal semantics for decoders that turn
            # is_causal off when a mask is supplied. Never mark a user tensor.
            result = result.view_as(result)
            result._metalport_causal = True
        return result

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
            and attn_implementation == "flex_attention"
            and getattr(self, "_supports_flex_attn", False)
        ):
            return FLEX
        if (enabled() and state and state.device == "mps" and attn_implementation == "flash_attention_2"
                and getattr(self, "_supports_sdpa", False)):
            from os import getenv
            from . import hf_sdpa, attention_math
            owner = sys.modules.get(type(self).__module__)
            local = owner and any(name.endswith("_ATTENTION_CLASSES") and isinstance(reg,dict) and
                                  "sdpa" in reg for name,reg in vars(owner).items())
            if (not self._supports_flash_attn or local or attention_math.enabled()
                    or getenv("METALPORT_HF_SDPA") == "1"):
                hf_sdpa.attach(cleanup,self,state)
                return original(self,"sdpa",*args,**kwargs)
        if (
            enabled()
            and state
            and state.device == "mps"
            and attn_implementation == "flash_attention_2"
            and self._supports_flash_attn
        ):
            if state.mode.linear_cache is not None:
                from .decode import attach as optimize

                optimize(cleanup, type(self).__module__)
            # Transformers 4.57 uses a separate packed-QKV registry here.
            owner = sys.modules.get(type(self).__module__)
            registry = getattr(owner, "MODERNBERT_ATTENTION_FUNCTION", None)
            if isinstance(registry, dict) and id(registry) not in installed:
                require(
                    KEY not in registry, "Packed attention backend name already in use"
                )
                registry[KEY] = packed_encoder
                cleanup.callback(registry.pop, KEY, None)
                installed.add(id(registry))
            return KEY
        return original(self, attn_implementation, *args, **kwargs)

    installed = set()
    with ExitStack() as cleanup:
        state = _active.get()
        if state and state.mode.linear_cache is not None:
            from .decode import attach as optimize

            for name in tuple(sys.modules):
                if name.startswith("transformers.models.") and ".modeling_" in name:
                    optimize(cleanup, name)
        if reserve_kv.get() and not state.training:
            from .kv_reserve import install as install_reserve

            cleanup.enter_context(install_reserve())
        for registry, key, fn in [
            (module.ALL_ATTENTION_FUNCTIONS, KEY, attention),
            (masks, KEY, padding),
            (module.ALL_ATTENTION_FUNCTIONS, FLEX, flex),
            (masks, FLEX, flex_mask),
        ]:
            require(key not in registry, "Attention backend name already in use")
            registry.register(key, fn)
            cleanup.callback(registry._global_mapping.pop, key, None)
        if transformers_fp32.get() and not state.training:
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
    version = getattr(sys.modules.get("transformers"), "__version__", "")
    if not hasattr(module, "PreTrainedModel"):
        return
    if version.startswith("4.57."):
        stack.enter_context(install(module))
    elif version.startswith("5.25."):
        from .hf_sdpa import install as install_sdpa
        install_sdpa(stack, module.PreTrainedModel)


class Loader(SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        stack = self.stack
        del self.stack
        attach(stack, module)
