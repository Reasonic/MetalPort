"""Opt-in, shape-aligned FP32 inference for full-attention Transformers decoders."""

import inspect
from threading import get_ident

import torch
from torch.export import Dim

from .graph import capture_dynamic
from .graph_alignment import align_decode
from .graph_ops import require


class _Forward(torch.nn.Module):
    """Expose position IDs and the live portion of a disjoint KV allocation."""

    def __init__(self, model, transformers):
        super().__init__()
        self.model = model
        self.cache = transformers.StaticCache
        # ALiBi decoders can derive positions from a 2D key mask.
        self.explicit_positions = (
            "position_ids" in inspect.signature(model.forward).parameters
        )
        self.modern = int(transformers.__version__.split(".")[0]) >= 5

    def forward(self, tokens, positions, mask, bank):
        width = mask.shape[-1]
        kv = bank[..., :width, :]
        cache = self.cache(config=self.model.config, max_cache_len=width)
        for i, layer in enumerate(cache.layers):
            layer.keys = kv[i, 0]
            layer.values = kv[i, 1]
            layer.device = kv.device
            layer.dtype = kv.dtype
            layer.is_initialized = True
            if self.modern:
                layer.cumulative_length = positions[:1].clone()
        options = (
            dict(cache=cache)
            if self.modern
            else dict(past_key_values=cache, cache_position=positions)
        )
        if self.explicit_positions:
            options["position_ids"] = positions[None]
        else:
            mask = torch.isfinite(mask[:, 0, -1, :]).long()
        result = self.model(
            input_ids=tokens,
            attention_mask=mask,
            use_cache=True,
            output_attentions=False,
            return_dict=True,
            **options,
        )
        # Keep the returned scores independent of the padded vocabulary buffer.
        return result.logits[:, -1].clone()


class CausalReplay:
    """One unpadded FP32 sequence, with an owned cache and two exported graphs.

    Use capture_decoder from inside torch.inference_mode(). Keep the model in
    eval mode and its weights, configuration and numerical settings unchanged.
    The model is not called from Python during replay. Reuse this object across
    prompts by calling prefill again. Prefix refreshes are selected by the
    captured operation shapes, with no reference forward at generation time.
    """

    def __init__(self, model, capacity):
        import transformers

        require(
            torch.is_inference_mode_enabled()
            and isinstance(model, torch.nn.Module)
            and all(not layer.training for layer in model.modules()),
            "Capture an eval model under torch.inference_mode()",
        )
        cfg = model.config
        require(
            type(capacity) is int
            and capacity >= 4
            and capacity <= (getattr(cfg, "max_position_embeddings", None) or capacity),
            "Expected a capacity from 4 through the model context limit",
        )
        require(
            not getattr(cfg, "is_encoder_decoder", False)
            and not getattr(cfg, "sliding_window", None)
            and not getattr(cfg, "multi_query", False)
            and all(
                kind == "full_attention"
                for kind in (getattr(cfg, "layer_types", None) or [])
            ),
            "Expected full causal self-attention in every block",
        )
        require(
            getattr(cfg, "_attn_implementation", None) in ("sdpa", "eager"),
            "Expected native SDPA or eager attention",
        )
        require(
            all(p.is_mps and p.dtype == torch.float32 for p in model.parameters()),
            "Expected FP32 model parameters on MPS",
        )
        heads = cfg.num_attention_heads
        groups = getattr(cfg, "num_key_value_heads", None) or heads
        depth = cfg.num_hidden_layers
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
        require(
            0 < groups <= heads
            and heads % groups == 0
            and 0 < 2 * depth * groups * (capacity + 1) * dim < 2**31
            and max(heads * capacity, cfg.vocab_size) * capacity < 2**31,
            "Invalid cache dimensions or projection too large for MPS",
        )
        self.capacity = capacity
        self._thread = get_ident()
        self._history = None
        self.refreshes = self.incremental = 0
        # The spare slot keeps the active cache strided at maximum capacity.
        self._bank = torch.zeros(
            depth, 2, 1, groups, capacity + 1, dim, device="mps", dtype=torch.float32
        )
        self._positions = torch.arange(capacity, device="mps")
        self._visible = torch.zeros(
            (1, 1, 1, capacity), device="mps", dtype=torch.float32
        )
        wrapped = _Forward(model, transformers).eval()
        tokens = torch.zeros(1, 3, device="mps", dtype=torch.long)
        seq = Dim("prefix_length", min=2, max=capacity)
        ctx = Dim("cache_length", min=1, max=capacity)
        options = dict(mutable_inputs=(3,), state_mode="journal")
        self._prefill = capture_dynamic(
            wrapped,
            self._inputs(tokens, True),
            ({1: seq}, {0: seq}, {2: seq, 3: seq}, {}),
            **options,
        )
        self._decode = capture_dynamic(
            wrapped, self._inputs(tokens, False), ({}, {}, {3: ctx}, {}), **options
        )
        self.alignment = align_decode(self._decode.program, capacity, heads, dim, depth)

    @property
    def length(self):
        return self._history.size(1) if self._history is not None else 0

    def _inputs(self, ids, full):
        n = ids.size(1)
        if full:
            positions = self._positions[:n]
            future = positions[None, :] > positions[:, None]
            mask = (
                self._visible[..., :n]
                .expand(1, 1, n, n)
                .masked_fill(future, -torch.inf)
            )
            return ids, positions, mask, self._bank
        return (
            ids[:, -1:],
            self._positions[n - 1 : n],
            self._visible[..., :n],
            self._bank,
        )

    def _validate(self, ids):
        require(
            self._thread == get_ident() and torch.is_inference_mode_enabled(),
            "Use the capture thread in torch.inference_mode()",
        )
        require(
            type(ids) is torch.Tensor
            and ids.is_mps
            and ids.dtype == torch.long
            and ids.layout == torch.strided
            and ids.ndim == 2
            and ids.size(0) == 1
            and 0 < ids.size(1) <= self.capacity,
            "Expected one nonempty unpadded MPS int64 sequence within capacity",
        )

    def _run(self, ids, full):
        graph = self._prefill if full else self._decode
        # The graph journal rolls back cache writes on failure. Only commit
        # the token prefix once the synchronized replay succeeds.
        out = graph.replay(*self._inputs(ids, full))
        self._history = ids
        return out

    def prefill(self, ids):
        """Start or replace a sequence with [1, N] token IDs. Return [1, vocab]."""
        self._validate(ids)
        return self._run(
            ids.clone(memory_format=torch.contiguous_format), ids.size(1) > 1
        )

    def step(self, token):
        """Append one [1, 1] token, returning next-token logits [1, vocab]."""
        self._validate(token)
        require(
            self.length and self.length < self.capacity and token.size(1) == 1,
            "Prefill first, then append one token within capacity",
        )
        ids = torch.cat((self._history, token), dim=1)
        refresh = ids.size(1) in self.alignment.refresh
        out = self._run(ids, refresh)
        if refresh:
            self.refreshes += 1
        else:
            self.incremental += 1
        return out
