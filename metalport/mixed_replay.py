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
    batch: int = 1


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


class _Pair(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        import transformers
        from .causal_replay import _Forward

        self.one = _Forward(model, transformers)

    def forward(self, x, p, m, b, y, q, n, c):
        return self.one(x, p, m, b), self.one(y, q, n, c)


class MixedDecoder:
    """One pair of exported graphs, independent caches and optional grouped decode.

    Positions start at zero in each row. Masked padding is never embedded.
    Use lengths to inspect current live sizes. Counters count individual row
    appends, excluding prefill and paused rows. Keep exclusive access.
    """

    def __init__(self, model, capacity, max_batch, grouped=False):
        require(
            type(max_batch) is int and max_batch > 0, "Expected a positive batch limit"
        )
        require(
            type(grouped) is bool and (not grouped or 1 < max_batch <= 4),
            "Group two to four BF16 rows",
        )
        if grouped:
            from .queue_bridge import _REVISION

            require(
                torch.version.git_version == _REVISION,
                "Grouped decode needs the tested PyTorch 2.14 build",
            )
        self._pair = None
        self._model = model
        self._plan = CausalReplay(model, capacity, max_batch if grouped else 1)
        if grouped:
            self._plan._bank = self._plan._bank[:, :, :1].contiguous()
        # Per-head reductions can round differently even when the batch
        # size and all live lengths match. Keep those graphs serial.
        self.group_fallback = None
        if grouped and self._plan.alignment.per_head_normalization:
            self.group_fallback = "per-head normalization"
        self.grouped = grouped and self.group_fallback is None
        self._validated_batches = set()
        self.group_calls = 0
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
                row = _Row(row.ids, bank, row.scores, row.batch)
            taken.add(i)
            rows.append(row)
        result = self._scores(rows)
        self._rows = tuple(rows)
        self._plan._bank = rows[0].bank
        return result

    def prefill_compact(self, ids, attention_mask, position_ids, *, replace_rows=None):
        """Compact interior holes with explicit zero-based positions on live tokens."""
        self._check(ids)
        require(
            type(position_ids) is torch.Tensor
            and position_ids.shape == ids.shape
            and position_ids.dtype == torch.long
            and position_ids.layout == torch.strided
            and (position_ids.is_cpu or position_ids.is_mps),
            "Expected integer positions matching the tokens",
        )
        mask = _mask(attention_mask, ids.shape)
        counts = mask.sum(1).tolist()
        require(
            all(0 < n <= self.capacity for n in counts),
            "Empty or oversized compact prompt",
        )
        pos = position_ids.cpu()
        require(
            all(
                torch.equal(pos[i][mask[i]], torch.arange(n, device="cpu"))
                for i, n in enumerate(counts)
            ),
            "Live positions must start at zero and advance by one",
        )
        dense = ids.new_zeros((len(counts), max(counts)))
        for i, n in enumerate(counts):
            index = mask[i].nonzero().flatten().to(ids.device)
            dense[i, :n] = ids[i].index_select(0, index)
        live = (
            torch.arange(max(counts), device="cpu")[None, :]
            < torch.tensor(counts, device="cpu")[:, None]
        )
        return self.prefill(dense, live, replace_rows=replace_rows)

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

    def ready_groups(self, active_mask=None):
        """Indices of active rows that can share a decode graph shape."""
        self._owner()
        b = len(self._rows)
        require(b > 0, "Prefill before scheduling")
        flags = [True] * b if active_mask is None else _mask(active_mask, (b,)).tolist()
        groups = {}
        for i, (row, active) in enumerate(zip(self._rows, flags)):
            if not active:
                continue
            require(row.ids.size(1) < self.capacity, "Active sequence is at capacity")
            # The plan owns all banks, hence dtype, layout and device are fixed.
            groups.setdefault(row.ids.size(1), []).append(i)
        return tuple(tuple(ids) for ids in groups.values())

    def _batch(self, rows, token, indices):
        # Private packed bank. A later failure can discard the whole group.
        batch = len(indices)
        states = [rows[i] for i in indices]
        histories = [
            torch.cat((s.ids, token[i : i + 1]), 1) for s, i in zip(states, indices)
        ]
        ids = torch.cat(histories)
        bank = torch.cat([s.bank for s in states], 2)
        full = (
            any(s.batch != batch for s in states)
            or ids.size(1) in self._plan._alignments[batch - 1].refresh
        )
        out = self._forward(ids, bank, full)
        if batch not in self._validated_batches:
            # Qualify the first packed step of each batch size before
            # committing any result. Reference banks never alias live rows.
            width = ids.size(1)
            for j, history in enumerate(histories):
                ref = self._forward(history, torch.zeros_like(states[j].bank), True)
                if not (
                    torch.equal(ref.scores, out.scores[j : j + 1])
                    and torch.equal(
                        ref.bank[..., :width, :], bank[:, :, j : j + 1, ..., :width, :]
                    )
                ):
                    self.grouped = False
                    self.group_fallback = "score or live cache mismatch"
                    return None
            self._validated_batches.add(batch)
        for j, i in enumerate(indices):
            rows[i] = _Row(
                histories[j],
                bank[:, :, j : j + 1].contiguous(),
                out.scores[j : j + 1].clone(),
                batch,
            )
        return batch * int(full)

    def capture_pairs(self):
        """Capture two independent live prefix lengths in one exported call.

        This opt-in correctness path recomputes both unpadded prefixes on
        a step. It does not combine their matrix operations or assume that
        padded and unpadded attention have interchangeable rounding.
        """
        from .graph import capture_dynamic

        self._owner()
        require(self.max_batch >= 2 and self._pair is None)

        def example(length, name):
            dim = torch.export.Dim(name, min=2, max=self.capacity)
            ids = torch.zeros(1, length, device="mps", dtype=torch.long)
            return self._pair_inputs(ids, torch.zeros_like(self._plan._bank)), (
                {1: dim},
                {0: dim},
                {2: dim, 3: dim},
                {},
            )

        a, sa = example(2, "left")
        b, sb = example(3, "right")
        self._pair = capture_dynamic(
            _Pair(self._model).eval(),
            a + b,
            sa + sb,
            mutable_inputs=(3, 7),
            state_mode="journal",
        )

    def _pair_inputs(self, ids, bank):
        ids, positions, mask, bank = self._plan._inputs(ids, True, bank)
        return ids, positions.clone(), mask, bank

    def _pair_step(self, rows, token, indices):
        histories = [torch.cat((rows[i].ids, token[i : i + 1]), 1) for i in indices]
        args = tuple(
            x
            for ids, i in zip(histories, indices)
            for x in self._pair_inputs(ids, rows[i].bank)
        )
        scores = self._pair.replay(*args)
        for i, ids, score in zip(indices, histories, scores, strict=True):
            rows[i] = _Row(ids, rows[i].bank, score)

    def step(self, token, active_mask=None):
        """Append [batch, 1] IDs. False rows retain their previous scores and cache."""
        self._check(token)
        b = len(self._rows)
        require(token.shape == (b, 1), "Prefill first and append one token per row")
        groups = self.ready_groups(active_mask)
        rows = list(self._rows)
        refreshes = packed = 0
        with transaction():
            if (
                self._pair is not None
                and len(groups) == 2
                and all(len(g) == 1 for g in groups)
            ):
                self._pair_step(rows, token, (groups[0][0], groups[1][0]))
                refreshes = 2
                todo = ()
            else:
                todo = groups
            for indices in todo:
                if self.grouped and len(indices) > 1:
                    updated = self._batch(rows, token, indices)
                    if updated is not None:
                        refreshes += updated
                        packed += 1
                        continue
                for i in indices:
                    old = rows[i]
                    ids = torch.cat((old.ids, token[i : i + 1]), dim=1)
                    full = old.batch != 1 or ids.size(1) in self._plan.alignment.refresh
                    rows[i] = self._forward(ids, old.bank, full)
                    refreshes += int(full)
            result = self._scores(rows)
        self._rows = tuple(rows)
        self._plan._bank = rows[0].bank
        self.group_calls += packed
        self.incremental += sum(map(len, groups)) - refreshes
        self.refreshes += refreshes
        return result
