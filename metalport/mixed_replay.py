"""Mixed-length inference with independent positions and shared decoder graphs."""

from dataclasses import dataclass
from threading import get_ident

import torch

from .causal_replay import CausalReplay
from .graph_ops import require
from .graph_transaction import current, transaction


@dataclass(frozen=True)
class _Row:
    ids: torch.Tensor
    bank: torch.Tensor
    scores: torch.Tensor


def _mask(t, shape):
    require(
        type(t) is torch.Tensor
        and t.layout == torch.strided
        and t.shape == shape
        and (t.is_mps or t.is_cpu)
        and t.dtype in (torch.bool, torch.uint8, torch.int32, torch.int64),
        "Expected a boolean or binary integer mask matching the batch",
    )
    host = t.cpu()
    require(
        t.dtype == torch.bool or bool(((host == 0) | (host == 1)).all()),
        "Expected zero or one mask entries",
    )
    return host.bool()


class MixedDecoder:
    """One pair of exported graphs, independent caches and serial row replay.

    Positions start at zero in each row. Masked padding is never embedded.
    Use lengths to inspect current live sizes. Counters count individual row
    appends, excluding prefill and paused rows. Keep exclusive access.
    """

    def __init__(self, model, capacity, max_batch):
        require(
            type(max_batch) is int and max_batch > 0, "Expected a positive batch limit"
        )
        self._plan = CausalReplay(model, capacity)
        self.capacity = capacity
        self.max_batch = max_batch
        self._rows = ()
        self.incremental = self.refreshes = 0

    @property
    def lengths(self):
        return tuple(r.ids.size(1) for r in self._rows)

    def _owner(self):
        require(
            self._plan._thread == get_ident()
            and torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled("mps")
            and current() is None,
            "Use the capture thread under inference_mode outside other transactions",
        )

    def _check(self, ids):
        self._owner()
        require(
            type(ids) is torch.Tensor
            and ids.dtype == torch.long
            and ids.is_mps
            and ids.layout == torch.strided
            and ids.ndim == 2
            and 0 < ids.size(0) <= self.max_batch
            and 0 < ids.size(1)
            and ids.numel() < 2**31,
            "Expected nonempty int64 MPS token rows within the captured batch size",
        )

    def _forward(self, ids, bank, full):
        graph = self._plan._prefill if full else self._plan._decode
        scores = graph.replay(*self._plan._inputs(ids, full, bank))
        return _Row(ids, bank, scores)

    @staticmethod
    def _scores(rows):
        # Keep the previous scores private. A caller may modify its output.
        result = torch.cat([r.scores for r in rows])
        torch.mps.synchronize()
        return result

    def _indices(self, indices):
        if type(indices) is torch.Tensor:
            require(
                indices.ndim == 1
                and indices.dtype in (torch.int32, torch.int64)
                and (indices.is_cpu or indices.is_mps)
                and indices.layout == torch.strided
                and indices.numel() <= self.max_batch,
                "Expected a vector of row numbers",
            )
            indices = indices.tolist()
        require(
            type(indices) in (tuple, list)
            and 0 < len(indices) <= self.max_batch
            and all(type(i) is int and 0 <= i < len(self._rows) for i in indices),
            "Expected current row numbers within the batch limit",
        )
        return tuple(indices)

    def select_rows(self, indices):
        """Reorder, drop or duplicate rows. Copies own separate cache storage."""
        self._owner()
        indices = self._indices(indices)
        taken = set()
        rows = []
        for i in indices:
            row = self._rows[i]
            if i in taken:
                # Tokens and logits are immutable internally. Copy only the
                # live KV prefix since subsequent appends write into the bank.
                n = row.ids.size(1)
                bank = torch.zeros_like(row.bank)
                bank[..., :n, :].copy_(row.bank[..., :n, :])
                row = _Row(row.ids, bank, row.scores)
            taken.add(i)
            rows.append(row)
        result = self._scores(rows)
        self._rows = tuple(rows)
        self._plan._bank = rows[0].bank
        return result

    def prefill(self, ids, attention_mask=None, *, replace_rows=None):
        """Start a batch or replace selected rows. Return scores for the entire batch.

        True mask entries must form one nonempty span per input row.
        """
        self._check(ids)
        b, n = ids.shape
        if replace_rows is None:
            destinations = tuple(range(b))
            rows = [None] * b
        else:
            destinations = self._indices(replace_rows)
            require(
                len(destinations) == b == len(set(destinations)),
                "Expected one distinct destination per prompt",
            )
            rows = list(self._rows)
        if attention_mask is None:
            spans = [(0, n)] * b
        else:
            mask = _mask(attention_mask, ids.shape)
            counts = mask.sum(1).tolist()
            starts = mask.to(torch.uint8).argmax(1).tolist()
            spans = list(zip(starts, counts))
            require(
                all(
                    size and bool(mask[i, start : start + size].all())
                    for i, (start, size) in enumerate(spans)
                ),
                "Expected one nonempty contiguous token span per row",
            )
        require(
            all(size <= self.capacity for _, size in spans), "Prompt exceeds capacity"
        )
        with transaction():
            for i, (start, size) in enumerate(spans):
                dest = destinations[i]
                tokens = ids[i : i + 1, start : start + size].clone(
                    memory_format=torch.contiguous_format
                )
                if dest < len(self._rows):
                    bank = self._rows[dest].bank
                elif dest == 0:
                    bank = self._plan._bank
                else:
                    bank = torch.zeros_like(self._plan._bank)
                rows[dest] = self._forward(tokens, bank, size > 1)
            result = self._scores(rows)
        self._rows = tuple(rows)
        return result

    def step(self, token, active_mask=None):
        """Append [batch, 1] IDs. False rows retain their previous scores and cache."""
        self._check(token)
        b = len(self._rows)
        require(token.shape == (b, 1), "Prefill first and append one token per row")
        flags = [True] * b if active_mask is None else _mask(active_mask, (b,)).tolist()
        require(
            all(
                not active or size < self.capacity
                for active, size in zip(flags, self.lengths)
            ),
            "Active sequence is at capacity",
        )
        rows = list(self._rows)
        refreshes = 0
        with transaction():
            for i, active in enumerate(flags):
                if not active:
                    continue
                old = rows[i]
                ids = torch.cat((old.ids, token[i : i + 1]), dim=1)
                full = ids.size(1) in self._plan.alignment.refresh
                rows[i] = self._forward(ids, old.bank, full)
                refreshes += int(full)
            result = self._scores(rows)
        self._rows = tuple(rows)
        self.incremental += sum(flags) - refreshes
        self.refreshes += refreshes
        return result
