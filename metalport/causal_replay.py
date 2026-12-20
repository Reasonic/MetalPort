"""Opt-in, shape-aligned inference for full-attention Transformers decoders."""

import inspect
from threading import get_ident

import torch
from torch.export import Dim

from .graph import capture_dynamic
from .graph_alignment import align_decode
from .graph_ops import require
from .graph_transaction import current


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
    """Unpadded sequences of equal length, with an owned cache and two exported graphs.

    Use capture_decoder from inside torch.inference_mode(). Keep the model in
    eval mode and its weights, configuration and numerical settings unchanged.
    The model is not called from Python during replay. Reuse this object across
    prompts by calling prefill again. Prefix refreshes are selected by the
    captured operation shapes, with no reference forward at generation time.
    BF16 can use batches up to max_batch. Each prefill selects the schedule
    for its batch size. Every step must keep that size until the next prefill.
    """

    def __init__(self, model, capacity, max_batch=1):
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
        first = next(model.parameters(), None)
        require(
            first is not None and not torch.is_autocast_enabled("mps"),
            "Expected decoder parameters with MPS autocast off",
        )
        dtype = first.dtype
        require(
            dtype in (torch.float32, torch.bfloat16)
            and all(p.is_mps and p.dtype == dtype for p in model.parameters()),
            "Expected uniform FP32 or BF16 model parameters on MPS",
        )
        require(
            type(max_batch) is int
            and max_batch >= 1
            and (dtype == torch.bfloat16 or max_batch == 1),
            "Multiple sequences require a BF16 decoder",
        )
        self.max_batch = max_batch
        heads = cfg.num_attention_heads
        groups = getattr(cfg, "num_key_value_heads", None) or heads
        if getattr(cfg, "multi_query", False):
            groups = 1
        depth = cfg.num_hidden_layers
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
        require(
            0 < groups <= heads
            and heads % groups == 0
            and 0 < 2 * depth * groups * max_batch * (capacity + 1) * dim < 2**31
            and max(heads * capacity, cfg.vocab_size) * capacity * max_batch < 2**31,
            "Invalid cache dimensions or projection too large for MPS",
        )
        self.capacity = capacity
        self._thread = get_ident()
        self._history = None
        self.refreshes = self.incremental = 0
        # The spare slot keeps the active cache strided at maximum capacity.
        dynamic = max_batch > 1
        example = min(2, max_batch)
        self._bank = torch.zeros(
            depth, 2, example, groups, capacity + 1, dim, device="mps", dtype=dtype
        )
        self._positions = torch.arange(capacity, device="mps")
        self._visible = torch.zeros((1, 1, 1, capacity), device="mps", dtype=dtype)
        wrapped = _Forward(model, transformers).eval()
        tokens = torch.zeros(example, 3, device="mps", dtype=torch.long)
        seq = Dim("prefix_length", min=2, max=capacity)
        ctx = Dim("cache_length", min=1, max=capacity)
        inputs, bank = {}, {}
        if dynamic:
            batch = Dim("batch_size", min=1, max=max_batch)
            inputs = {0: batch}
            bank = {2: batch}
        options = dict(mutable_inputs=(3,), state_mode="journal")
        self._prefill = capture_dynamic(
            wrapped,
            self._inputs(tokens, True),
            ({**inputs, 1: seq}, {0: seq}, {**inputs, 2: seq, 3: seq}, bank),
            **options,
        )
        self._decode = capture_dynamic(
            wrapped,
            self._inputs(tokens, False),
            (inputs, {}, {**inputs, 3: ctx}, bank),
            **options,
        )
        if dtype == torch.bfloat16:
            from .bf16_alignment import align_bfloat

            self._alignments = align_bfloat(
                self._decode.program, capacity, heads, dim, depth, max_batch
            )
        else:
            self._alignments = (
                align_decode(self._decode.program, capacity, heads, dim, depth),
            )
        self.alignment = self._alignments[0]

    @property
    def length(self):
        return self._history.size(1) if self._history is not None else 0

    def _inputs(self, ids, full, bank=None):
        if bank is None:
            bank = self._bank
        n = ids.size(1)
        if full:
            positions = self._positions[:n]
            future = positions[None, :] > positions[:, None]
            mask = (
                self._visible[..., :n]
                .expand(ids.size(0), 1, n, n)
                .masked_fill(future, -torch.inf)
            )
            return ids, positions, mask, bank
        return (
            ids[:, -1:].contiguous(),
            self._positions[n - 1 : n],
            self._visible[..., :n].expand(ids.size(0), 1, 1, n).contiguous(),
            bank,
        )

    def _validate(self, ids):
        require(current() is None, "Decoder calls manage their own state boundary")
        require(
            self._thread == get_ident()
            and torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled("mps"),
            "Use the capture thread in torch.inference_mode() with MPS autocast off",
        )
        require(
            type(ids) is torch.Tensor
            and ids.is_mps
            and ids.dtype == torch.long
            and ids.layout == torch.strided
            and ids.ndim == 2
            and 1 <= ids.size(0) <= self.max_batch
            and 0 < ids.size(1) <= self.capacity,
            "Expected unpadded MPS int64 sequences within the captured batch and capacity",
        )

    def _run(self, ids, full):
        graph = self._prefill if full else self._decode
        # The graph journal rolls back cache writes on failure. Only commit
        # the token prefix once the synchronized replay succeeds.
        # A changed batch uses a new allocation. Preserve the old bank and
        # history if a prefill fails, including after the last layer writes.
        previous = self._bank
        if previous.size(2) != ids.size(0):
            shape = list(previous.shape)
            shape[2] = ids.size(0)
            self._bank = previous.new_zeros(shape)
        try:
            out = graph.replay(*self._inputs(ids, full))
        except BaseException:
            self._bank = previous
            raise
        self._history = ids
        if self.max_batch > 1:
            self.alignment = self._alignments[ids.size(0) - 1]
        return out

    def prefill(self, ids):
        """Start or replace a sequence with [batch, N] token IDs. Return [batch, vocab]."""
        self._validate(ids)
        return self._run(
            ids.clone(memory_format=torch.contiguous_format), ids.size(1) > 1
        )

    def step(self, token):
        """Append one [batch, 1] column, returning next-token logits [batch, vocab]."""
        self._validate(token)
        require(
            self.length
            and self.length < self.capacity
            and token.size(1) == 1
            and token.size(0) == self._history.size(0),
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
