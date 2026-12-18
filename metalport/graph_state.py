"""Runtime index checks and bounded state updates for dynamic MPS graphs."""

from contextvars import ContextVar
import operator

import torch

from .graph_ops import require
from .runtime import record

_checked_spans = ContextVar("metalport_checked_spans", default=None)
# Narrow updates helped the MPS implementation in 2.9. On 2.14, native
# index_copy_ was already efficient. Keep all unmeasured versions native.
_SLICE_WRITES = torch.__version__.startswith("2.9.")


def _commit_plan(graph, writes, sites):
    """Prove all state writes select rows on a single original input axis.

    Only select() may remove an axis. Transposes, arbitrary views and mixed
    mutation types retain the whole-buffer copy. A guard can represent many
    layers, but each slot has to use the same guard and axis throughout.
    """
    aten = torch.ops.aten
    inputs = [n for n in graph.nodes if n.op == "placeholder"]
    plan = {}
    for node in writes:
        if node.target != aten.index_copy_.default or node not in sites:
            return {}
        base, dim = node.args[:2]
        axis = dim % base.meta["val"].ndim
        while base.target == aten.select.int:
            parent, selected = base.args[:2]
            if selected % parent.meta["val"].ndim <= axis:
                axis += 1
            base = parent
        if base not in inputs:
            return {}
        slot = inputs.index(base)
        step = (axis, sites[node])
        if plan.setdefault(slot, step) != step:
            return {}
    return plan


def _checked_index(table, index, dim, source=None, axis=None, site=None):
    limit = table.numel() if dim is None else table.size(dim)
    # A selector can address any row of its source, even for topk(1).
    # A smaller table needs the same value check as an external route.
    if source is None or source.size(axis) > limit:
        record("graph/dynamic_index_check")
        spans = _checked_spans.get()
        if (
            index.ndim == 1
            and index.dtype in (torch.int32, torch.int64)
            and 0 < index.numel() <= 64
        ):
            # One short transfer for guard metadata, replacing the reduction
            # and scalar readback. Cache contents stay on the GPU.
            ids = index.tolist()
            start, end = min(ids), max(ids) + 1
            require(0 <= start and end <= limit, "Dynamic index out of bounds")
            if spans is not None:
                spans[site] = (
                    start,
                    end - start,
                    ids == list(range(start, end))
                    if end - start == len(ids)
                    else False,
                )
        else:
            require(
                bool(((index >= 0) & (index < limit)).all()),
                "Dynamic index out of bounds",
            )
    return index


def _checked_advanced(table, indices):
    """Guard ATen's list of optional broadcast indices at the point of use."""
    axis = 0
    valid = None
    for index in indices:
        if index is None:
            axis += 1
        elif index.dtype in (torch.bool, torch.uint8):
            require(
                table.shape[axis : axis + index.ndim] == index.shape,
                "Boolean index shape mismatch",
            )
            axis += index.ndim
        else:
            require(
                axis < table.ndim and index.dtype in (torch.int64, torch.int32),
                "Expected integer advanced indices",
            )
            size = table.size(axis)
            # Advanced indexing wraps negative offsets. Gather does not.
            ok = ((index >= -size) & (index < size)).all()
            valid = ok if valid is None else valid & ok
            axis += 1
    if valid is not None:
        record("graph/dynamic_index_check")
        require(bool(valid), "Dynamic advanced index out of bounds")
    return indices


class _Journal(dict):
    """Checked index spans and backups for one exclusive replay."""

    def __init__(self, args, commits):
        super().__init__()
        self.pending = {}
        self.saved = []
        self.pointers = set()
        for slot, (axis, site) in commits.items():
            value = args[slot]
            self.pointers.add(value.untyped_storage().data_ptr())
            self.pending.setdefault(site, []).append((value, axis))

    def save(self, site):
        # A shared guard can cover both K/V and every layer. Save all
        # affected slots before the first write through any of them.
        for tensor, axis in self.pending.pop(site, ()):
            if site in self:
                start, width, _ = self[site]
                tensor = tensor.narrow(axis, start, width)
                record("graph/journal_span")
            self.saved.append(
                (tensor, tensor.clone(memory_format=torch.contiguous_format))
            )
            record("graph/journal_snapshot")

    def restore(self):
        for dest, backup in self.saved:
            dest.copy_(backup)
        if self.saved:
            torch.mps.synchronize()
            record("graph/journal_restore")

    def independent(self, result):
        if (
            isinstance(result, torch.Tensor)
            and result.untyped_storage().data_ptr() in self.pointers
        ):
            return result.clone()
        return result


def _write_rows(dest, dim, index, src, site):
    """Lower a proven consecutive update to a single strided slice copy."""
    spans = _checked_spans.get()
    if isinstance(spans, _Journal):
        spans.save(site)
    if spans is not None and site in spans and _SLICE_WRITES:
        start, width, consecutive = spans[site]
        if (
            consecutive
            and index.dtype == torch.int64
            and index.ndim == 1
            and index.numel() == width
            and src.device == dest.device == index.device
            and dest.is_contiguous()
            and src.dtype == dest.dtype
            and dest.untyped_storage().data_ptr() != src.untyped_storage().data_ptr()
        ):
            view = dest.narrow(dim, start, width)
            if view.shape == src.shape:
                view.copy_(src)
                record("graph/slice_update")
                return dest
    return torch.ops.aten.index_copy_.default(dest, dim, index, src)


def _selector(index):
    # Only pass through views that preserve integer values.
    aten = torch.ops.aten
    while index.target in (
        aten.unsqueeze.default,
        aten.expand.default,
        aten.view.default,
        aten.reshape.default,
        aten.transpose.int,
    ):
        index = index.args[0]
    if index.target == operator.getitem and index.args[1] == 1:
        producer = index.args[0]
        if producer.target == aten.topk.default:
            axis = producer.args[2] if len(producer.args) > 2 else -1
            return producer.args[0], axis
    return None, None


def _index_key(index, frozen, positions, before, depth=0):
    """Number equivalent integer expressions without merging their storage.

    State is staged separately and _check_graph forbids other input writes.
    A fresh result can be used only up to its first possible write or alias.
    Each operand needs to be stable until *its consumer*, so later mutations
    of a counter cannot affect an earlier out-of-place sum.
    """
    if index in frozen:
        return index
    if depth >= 8:
        return None
    aten = torch.ops.aten
    kind = index.target
    if kind == aten.slice.Tensor and index.args[0] in frozen:
        return (kind, index.args, tuple(index.kwargs.items()))
    if kind not in (
        aten.arange.default,
        aten.clone.default,
        aten.add.Tensor,
        aten.sub.Tensor,
    ):
        return None
    value = index.meta.get("val")
    if not isinstance(value, torch.Tensor) or value.dtype not in (
        torch.int32,
        torch.int64,
    ):
        return None
    for use in index.users:
        if positions[use] >= before:
            continue
        if use.target in (
            _checked_index,
            aten.add.Tensor,
            aten.sub.Tensor,
            aten.clone.default,
            aten.index_select.default,
            aten.gather.default,
            aten.embedding.default,
        ):
            continue
        if (
            use.target in (aten.index_copy_.default, aten.scatter_.src)
            and use.args[0] is not index
        ):
            continue
        return None
    operands = []
    for arg in index.args:
        if isinstance(arg, torch.fx.Node):
            if arg.target == aten.sym_size.int:
                operands.append(arg)
            else:
                key = _index_key(arg, frozen, positions, positions[index], depth + 1)
                if key is None:
                    return None
                operands.append(key)
        elif type(arg) is int:
            operands.append(arg)
        else:
            return None
    return (kind, value.dtype, tuple(operands), tuple(index.kwargs.items()))


def _guard_indices(program, mutable_inputs=()):
    """Check actual replay indices immediately before the corresponding read."""
    aten = torch.ops.aten
    graph = program.graph
    count = 0
    mutable = False
    positions = {n: i for i, n in enumerate(graph.nodes)}
    inputs = [n for n in positions if n.op == "placeholder"]
    frozen = {n for i, n in enumerate(inputs) if i not in mutable_inputs}
    checked_limits = {}
    sites = {}
    for node in list(positions):
        mutable |= getattr(getattr(node.target, "_schema", None), "is_mutable", False)
        if node.target in (
            aten.index.Tensor,
            aten.index_put.default,
            aten.index_put_.default,
            aten._unsafe_index.Tensor,
        ):
            args = list(node.args)
            with graph.inserting_before(node):
                args[1] = graph.call_function(_checked_advanced, (args[0], args[1]))
            node.args = tuple(args)
            count += 1
            continue
        if node.target in (
            aten.gather.default,
            aten.index_select.default,
            aten.index_copy_.default,
            aten.scatter_.src,
        ):
            slot, dim = 2, node.args[1]
        elif node.target == aten.take_along_dim.default:
            slot, dim = 1, node.args[2] if len(node.args) > 2 else None
        elif node.target == aten.embedding.default:
            if node.args[1].op == "placeholder" and not mutable:
                continue  # Already checked during argument validation.
            slot, dim = 1, 0
        else:
            continue
        args = list(node.args)
        index = args[slot]
        # Reuse a previous stronger guard within this invocation only.
        # Never cache a concrete replay value or assume symbolic sizes match.
        table = args[0].meta.get("val")
        if (
            type(dim) is int
            and isinstance(table, torch.Tensor)
            and type(table.size(dim)) is int
        ):
            limit = table.size(dim)
            key = _index_key(index, frozen, positions, positions[node])
            if key is not None:
                if key in checked_limits and checked_limits[key][0] <= limit:
                    sites[node] = checked_limits[key][1]
                    continue
                checked_limits[key] = (limit, count)
        sites[node] = count
        source, axis = (None, None) if mutable else _selector(index)
        with graph.inserting_before(node):
            checked = graph.call_function(
                _checked_index, (args[0], index, dim, source, axis, count)
            )
            checked.meta.update(index.meta)
            positions[checked] = positions[node]
        args[slot] = checked
        node.args = tuple(args)
        count += 1
    if count:
        graph.lint()
        program.recompile()
    return count, sites


class ReplayState:
    """Install guards once. Keep values and backups local to each invocation."""

    def __init__(self, program, mutable_inputs, writes, journal):
        self.mutable_inputs = mutable_inputs
        self.journal = journal
        self.checked_indices, sites = _guard_indices(program, mutable_inputs)
        self._commits = _commit_plan(program.graph, writes, sites)
        if self.journal:
            require(
                self._commits and set(self._commits) == set(mutable_inputs),
                "Journal requires isolated index_copy_ writes on a common axis per input",
            )
            for node in program.graph.nodes:
                if node not in writes and getattr(
                    getattr(node.target, "_schema", None), "is_mutable", False
                ):
                    # Permit only scratch counters with their own allocation.
                    require(
                        node.target == torch.ops.aten.add_.Tensor
                        and node.args[0].target == torch.ops.aten.clone.default,
                        "Unknown mutation in journal replay",
                    )
        if self._commits and (self.journal or _SLICE_WRITES):
            for node in writes:
                node.target = _write_rows
                node.args = (*node.args, sites[node])
            program.recompile()

    def run(self, program, args, staged):
        spans = _Journal(args, self._commits) if self.journal else {}
        token = _checked_spans.set(spans if self._commits else None)
        try:
            result = program(*staged)
            if self.journal:
                require(not spans.pending, "Missing journal snapshot")
                result = torch.utils._pytree.tree_map(spans.independent, result)
            torch.mps.synchronize()
        except BaseException:
            if self.journal:
                spans.restore()
            raise
        finally:
            _checked_spans.reset(token)
        if self.mutable_inputs and not self.journal:
            for i in self.mutable_inputs:
                dest, src = args[i], staged[i]
                if i in self._commits and dest.nbytes >= 16 * 1024 * 1024:
                    axis, site = self._commits[i]
                    if site in spans:
                        start, width, _ = spans[site]
                        if 4 * width <= dest.size(axis):
                            dest = dest.narrow(axis, start, width)
                            src = src.narrow(axis, start, width)
                            record("graph/partial_commit")
                dest.copy_(src)
            torch.mps.synchronize()
        return result
