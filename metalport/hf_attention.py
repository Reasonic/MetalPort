"""Optional Transformers SDPA backend for short masked grouped queries."""

import torch

from .runtime import Unsupported, record

_NAME = 'metalport_sdpa'


def _attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
               is_causal=None, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from .infer_paged import dense_decode

    # With an explicit mask, the standard backend may repeat KV before
    # dispatching SDPA. Try the unexpanded layout while it is still available.
    groups = getattr(module, 'num_key_value_groups', None)
    if (type(attention_mask) is torch.Tensor and not attention_mask.is_nested
            and not torch.is_grad_enabled() and not module.training
            and type(dropout) in (float, int) and dropout == 0
            and (is_causal is None or is_causal is False)
            and kwargs.get('sliding_window') is None and not kwargs.get('output_attentions')
            and kwargs.get('head_mask') is None and kwargs.get('softcap') is None
            and type(groups) is int and groups > 1
            and all(type(t) is torch.Tensor and not t.is_nested and t.ndim == 4 and t.is_mps
                    and t.device == query.device and t.dtype == query.dtype for t in (query,key,value))
            and query.dtype in (torch.float16,torch.bfloat16) and not torch.is_autocast_enabled('mps')
            and query.size(1) == groups * key.size(1)):
        result = dense_decode(query, key, value, attention_mask, scaling)
        if result is not None:
            record('attention/transformers_grouped')
            return result.transpose(1,2).contiguous(), None
    return sdpa_attention_forward(module, query, key, value, attention_mask,
                                  dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)


def register():
    """Register a separate attention and mask pair, returning its selection name.

    Call during setup, then pass the returned name to model.set_attn_implementation.
    Transformers is optional. Registration does not change the SDPA default.
    """
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as masks
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as functions

    entries = ((masks, masks['sdpa']), (functions, _attention))
    for registry, fn in entries:
        if _NAME in registry and registry[_NAME] is not fn:
            raise Unsupported("Transformers attention name already in use")
    for registry, fn in entries:
        if _NAME not in registry:
            registry.register(_NAME, fn)
    return _NAME
