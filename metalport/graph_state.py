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


_INDEXED_WRITES = (
    torch.ops.aten.index_reduce_.default,
    torch.ops.aten.scatter_reduce_.two,
    torch.ops.aten.scatter_.value,
    torch.ops.aten.index_fill_.int_Scalar,
    torch.ops.aten.index_fill_.int_Tensor,
)


def _compact_write(dest, index, source, accumulate=False, *, masked=False):
    """Update a logical row-major view, including strided cache destinations.

    MPS put_ support varies by build. Validate all dynamic lengths and
    positions before the first write. An indirect view may need repacking.
    """
    from .cache_pages import writable

    require(writable(dest), "Expected a disjoint writable state view")
    require(
        dest.dtype == source.dtype
        and dest.device == source.device == index.device
        and dest.layout == index.layout == source.layout == torch.strided
        and type(accumulate) is bool
        and dest.numel() < 2**31,
        "Invalid compact state update",
    )
    require(
        not any(torch._C._overlaps(dest, other) for other in (source, index)),
        "Compact state write cannot alias a source",
    )
    values = source.reshape(-1)
    if masked:
        require(
            index.dtype == torch.bool and not accumulate,
            "Expected a Boolean write mask",
        )
        require(
            torch.broadcast_shapes(dest.shape, index.shape) == dest.shape,
            "Mask exceeds state",
        )
        slots = index.expand_as(dest).reshape(-1).nonzero().flatten()
        require(values.numel() >= slots.numel(), "Masked scatter source is too short")
        values = values[: slots.numel()]
    else:
        require(
            index.dtype == torch.int64 and index.numel() == values.numel(),
            "Expected one int64 index per source element",
        )
        raw = index.reshape(-1)
        n = dest.numel()
        require(bool(((raw >= -n) & (raw < n)).all()), "Flat write index out of bounds")
        slots = torch.where(raw < 0, raw + n, raw)
        if not accumulate and slots.numel() > 1:
            ordered = slots.sort().values
            require(
                not bool((ordered[1:] == ordered[:-1]).any()),
                "Duplicate flat write index",
            )
    if slots.numel():
        packed = dest.contiguous().view(-1)
        if accumulate:
            packed.index_add_(0, slots, values)
        else:
            packed.index_copy_(0, slots, values)
        if not dest.is_contiguous():
            dest.copy_(packed.view_as(dest))
    record("graph/compact_write")
    return dest


def _index_reduce(
    dest, dim, index, source, reduce, *, include_self=True, inplace=False
):
    """Expand one row index as a zero-stride view for the MPS scatter kernel."""
    require(
        index.ndim == 1 and index.dtype in (torch.int32, torch.int64),
        "Expected a vector of integer indices",
    )
    require(dest.ndim > 0 and -dest.ndim <= dim < dest.ndim, "Invalid reduction axis")
    if inplace:
        require(
            dest.untyped_storage().data_ptr() != source.untyped_storage().data_ptr(),
            "Overlapping index reduction source",
        )
    require(reduce in ("prod", "mean", "amax", "amin"), "Unknown index reduction")
    expected = list(dest.shape)
    expected[dim] = index.numel()
    require(list(source.shape) == expected, "Invalid index reduction source shape")
    shape = [1] * dest.ndim
    shape[dim] = index.numel()
    rows = index.long().reshape(shape).expand_as(source)
    record("graph/index_reduce_scatter")
    fn = dest.scatter_reduce_ if inplace else dest.scatter_reduce
    return fn(dim, rows, source, reduce, include_self=include_self)


def _layout_extent(size, stride, offset):
    """Return the exclusive upper bound for a disjoint, positive-size layout."""
    from .cache_pages import _span

    require(
        len(size) == len(stride)
        and type(offset) is int
        and 0 <= offset < 2**31
        and all(type(n) is int and 0 < n < 2**31 for n in size)
        and all(type(s) is int and 0 <= s < 2**31 for s in stride)
        and _span(size, stride, offset),
        "Overlapping or unsupported strided state layout",
    )
    return offset + 1 + sum((n - 1) * s for n, s in zip(size, stride))


def _state_view(base, size, stride, storage_offset=None):
    """Check actual replay sizes against logical state, even in a larger allocation."""
    offset = 0 if storage_offset is None else storage_offset
    require(
        base.is_contiguous()
        and base.storage_offset() == 0
        and _layout_extent(size, stride, offset) <= base.numel(),
        "Strided view exceeds declared state",
    )
    record("graph/checked_state_view")
    return torch.as_strided(base, size, stride, offset)


def _view_input(dest, inputs, writes, layouts):
    """Only follow aliases that cannot introduce overlap into contiguous state."""
    aten = torch.ops.aten
    while dest not in inputs:
        if dest.target == aten.as_strided.default:
            # storage_offset is absolute. Trace only a whole state input,
            # never a slice whose logical boundaries would be bypassed.
            base, size, stride, *offset = dest.args
            while base in writes:
                base = base.args[0]
            if base not in inputs or dest.kwargs or len(offset) > 1:
                return None
            origin = offset[0] if offset and offset[0] is not None else 0
            if all(type(v) is int for v in (*size, *stride, origin)):
                _layout_extent(size, stride, origin)
            layouts.add(dest)
            return inputs.index(base)
        if dest.target == operator.getitem:
            group, index = dest.args
            if type(index) is not int or group.target not in (
                aten.split.Tensor,
                aten.split_with_sizes.default,
                aten.unbind.int,
            ):
                return None
            dest = group.args[0]
            continue
        if dest.target == aten.unfold.default:
            # An overlapping window cannot be restored by copying a snapshot.
            _, _, size, step = dest.args
            if type(size) is not int or type(step) is not int or step < size:
                return None
            dest = dest.args[0]
            continue
        if dest not in writes and dest.target not in (
            aten.diagonal.default,
            aten.select.int,
            aten.transpose.int,
            aten.permute.default,
            aten.slice.Tensor,
            aten.narrow.default,
            aten.view.default,
            aten.unsqueeze.default,
            aten.squeeze.dim,
            aten.squeeze.default,
            aten.detach.default,
            aten.alias.default,
            aten.t.default,
            aten.numpy_T.default,
        ):
            return None
        dest = dest.args[0]
    return inputs.index(dest)


def _indexed_mapping(node, inputs, writes, journal):
    """Map rows of a selected or permuted view to the original input."""
    aten = torch.ops.aten
    base, dim = node.args[:2]
    if node.target == aten.index_put_.default and journal:
        # The advanced-index guard records the chosen integer dimension.
        dim = dim.args[3]
    elif node.target != aten.index_copy_.default and not (
        journal
        and node.target
        in (
            aten.scatter_.src,
            aten.index_add_.default,
            aten.scatter_add_.default,
            *_INDEXED_WRITES,
        )
    ):
        return None
    if not base.meta["val"].ndim:
        return None
    axis = dim % base.meta["val"].ndim
    slices = []
    while base not in inputs:
        if base in writes:
            # In-place operations return the original destination.
            base = base.args[0]
            continue
        if base.target not in (
            aten.select.int,
            aten.transpose.int,
            aten.permute.default,
            aten.slice.Tensor,
        ):
            return None
        if len(base.args) < 2:
            return None
        parent, selected = base.args[:2]
        rank = parent.meta["val"].ndim
        if base.target == aten.select.int:
            if selected % rank <= axis:
                axis += 1
        elif base.target == aten.transpose.int:
            left, right = selected % rank, base.args[2] % rank
            if axis == left:
                axis = right
            elif axis == right:
                axis = left
        elif base.target == aten.permute.default:
            axis = selected[axis] % rank
        elif selected % rank == axis:
            if not journal or base.kwargs:
                return None
            bounds = base.args[2:]
            start, end, step = bounds + (None, None, 1)[len(bounds) :]
            # The guard sees the actual live view. A dynamic prefix [:n]
            # preserves each valid row's coordinate in its parent. A further
            # slice can depend on the clamped length (e.g. [:n][-1:]), so
            # retain the view snapshot in that case.
            if (
                not slices
                and isinstance(end, torch.fx.Node)
                and (start is None or type(start) is int and start == 0)
                and type(step) is int
                and step == 1
            ):
                base = parent
                continue
            if any(v is not None and type(v) is not int for v in bounds):
                return None
            if type(step) is not int or step <= 0:
                return None
            slices.append((start, end, step))
        base = parent
    return inputs.index(base), axis, tuple(reversed(slices))


def _commit_plan(graph, writes, sites, journal, views, layouts):
    """Staged copies require one guard and unchanged coordinates.

    Journaled writes can share a guard while using distinct coordinates.
    If we cannot prove a row mapping, save the actual non-overlapping view
    immediately before its write. Never assume a reshape preserves axes.
    """
    inputs = [n for n in graph.nodes if n.op == "placeholder"]
    plan = {}
    for node in writes:
        mapping = (
            _indexed_mapping(node, inputs, writes, journal) if node in sites else None
        )
        if mapping is None:
            if not journal:
                return {}
            slot = _view_input(node.args[0], inputs, writes, layouts)
            if slot is None:
                return {}
            plan.setdefault(slot, set())
            views.add(node)
            continue
        slot, axis, slices = mapping
        if journal:
            plan.setdefault(slot, set()).add((sites[node], axis, slices))
        elif plan.setdefault(slot, (axis, sites[node])) != (axis, sites[node]):
            return {}
    return plan


def _checked_index(table, index, dim, source=None, axis=None, site=None, prior=None):
    limit = table.numel() if dim is None else table.size(dim)
    # A selector can address any row of its source, even for topk(1).
    # A smaller table needs the same value check as an external route.
    if source is None or source.size(axis) > limit:
        record("graph/dynamic_index_check")
        spans = _checked_spans.get()
        if prior is not None and spans is not None and prior in spans:
            # Reuse only this invocation's immutable index span. Dynamic
            # destinations can be shorter, even for the same FX expression.
            start, width, _ = spans[prior]
            require(
                0 <= start and start + width <= limit, "Dynamic index out of bounds"
            )
            spans[site] = spans[prior]
            record("graph/index_span_reuse")
            return index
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
        elif isinstance(spans, _Journal) and site in spans.pending and index.numel():
            start, last = torch.stack([index.min(), index.max()]).tolist()
            require(0 <= start and last < limit, "Dynamic index out of bounds")
            spans[site] = (start, last + 1 - start, False)
        else:
            require(
                bool(((index >= 0) & (index < limit)).all()),
                "Dynamic index out of bounds",
            )
    return index


def _checked_advanced(table, indices, site=None, selected=None):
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
    spans = _checked_spans.get()
    if isinstance(spans, _Journal) and site in spans.pending:
        # Negative advanced indices wrap. Compute the span in the original
        # nonnegative coordinates, after validating all axes.
        index = indices[selected]
        if index.numel():
            normalized = torch.where(index < 0, index + table.size(selected), index)
            lo, hi = torch.stack((normalized.min(), normalized.max())).tolist()
            spans[site] = (lo, hi + 1 - lo, False)
        spans.save(site)
    return indices


def _original_interval(size, slices, start, width):
    """Resolve clamps and negative bounds against each actual replay size."""
    offset, stride = 0, 1
    for bounds in slices:
        rows = range(*slice(*bounds).indices(size))
        offset += rows.start * stride
        stride *= rows.step
        size = len(rows)
    require(0 <= start <= start + width <= size, "Invalid journal span")
    first = offset + start * stride
    return first, first + (width - 1) * stride + 1 if width else first


class _Journal(dict):
    """Checked index spans and backups for one exclusive replay."""

    def __init__(self, args, commits):
        super().__init__()
        self.pending = {}
        self.saved = []
        self.pointers = set()
        self.covered = {}
        for slot, guards in commits.items():
            value = args[slot]
            self.pointers.add(value.untyped_storage().data_ptr())
            for site, axis, slices in guards:
                self.pending.setdefault(site, []).append((slot, value, axis, slices))

    def save(self, site):
        # A guard can serve K/V in every layer. Back up newly touched
        # intervals only. Later overlapping writes must never replace
        # the snapshot from before the first write.
        for slot, tensor, axis, slices in self.pending.pop(site, ()):
            start, end = 0, tensor.size(axis)
            if site in self:
                start, end = _original_interval(end, slices, *self[site][:2])
            covered = self.covered.setdefault((slot, axis), [])
            cursor = start
            for left, right in sorted(covered):
                if left >= end:
                    break
                if cursor < left:
                    self._copy(tensor.narrow(axis, cursor, left - cursor))
                cursor = max(cursor, right)
                if cursor >= end:
                    break
            if cursor < end:
                self._copy(tensor.narrow(axis, cursor, end - cursor))
            covered.append((start, end))
            if site in self:
                record("graph/journal_span")

    def _copy(self, view):
        self.saved.append((view, view.clone(memory_format=torch.contiguous_format)))
        record("graph/journal_snapshot")

    def restore(self):
        # Cross-axis snapshots may intersect. Restore the earliest value last.
        for dest, backup in reversed(self.saved):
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


def _save_view(dest):
    """Snapshot the actual destination just before a non-indexed or mask write."""
    journal = _checked_spans.get()
    require(
        isinstance(journal, _Journal)
        and dest.untyped_storage().data_ptr() in journal.pointers,
        "Unexpected journal destination",
    )
    journal._copy(dest)
    record("graph/journal_view")
    return dest


def _save_rows(dest, site):
    """Snapshot a checked span without changing the indexed operation."""
    spans = _checked_spans.get()
    if isinstance(spans, _Journal):
        spans.save(site)
    return dest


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


def _index_key(index, frozen, positions, before, depth=0, through=None):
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
        aten.to.dtype_layout,
        aten.to.device,
        aten.to.dtype,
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
        if positions[use] >= before or use is through:
            continue
        if use.target in (
            _checked_index,
            aten._assert_tensor_metadata.default,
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
    if kind in (aten.to.dtype_layout, aten.to.device, aten.to.dtype):
        # to() can return the input. Check the original up to consumption
        # of the converted tensor. A write through either invalidates reuse.
        src = index.args[0]
        if src.meta["val"].dtype != value.dtype:
            return None
        return _index_key(src, frozen, positions, before, depth + 1, through=index)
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


def _guard_indices(program, mutable_inputs=(), *, nested_start=None):
    """Check indices at use, reserving distinct site IDs in nested graphs.

    Only outer embedding inputs have already been checked by validate().
    Nested calls share the parent's journal, so their sites cannot reuse a
    parent write ID even if their indices have the same shape.
    """
    aten = torch.ops.aten
    graph = program.graph
    start = 0 if nested_start is None else nested_start
    count = start
    mutable = False
    positions = {n: i for i, n in enumerate(graph.nodes)}
    inputs = [n for n in positions if n.op == "placeholder"]
    frozen = {n for i, n in enumerate(inputs) if i not in mutable_inputs}
    checked_limits = {}
    dynamic_spans = {}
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
            selected = None
            if node.target == aten.index_put_.default:
                # A boolean tensor may consume more than one axis. Limit
                # journaling to integer subscripts with known axis mapping.
                for dim, entry in enumerate(args[1]):
                    if entry is None:
                        continue
                    if entry.meta["val"].dtype not in (torch.int32, torch.int64):
                        selected = None
                        break
                    selected = dim
                if selected is not None:
                    sites[node] = count
            with graph.inserting_before(node):
                args[1] = graph.call_function(
                    _checked_advanced, (args[0], args[1], count, selected)
                )
            node.args = tuple(args)
            count += 1
            continue
        if node.target in (
            aten.gather.default,
            aten.index_select.default,
            aten.index_copy_.default,
            aten.scatter_.src,
            *_INDEXED_WRITES,
            aten.index_reduce.default,
            aten.scatter_reduce.two,
            aten.scatter.value,
            aten.scatter.src,
            aten.index_add_.default,
            aten.index_add.default,
            aten.scatter_add_.default,
            aten.scatter_add.default,
        ):
            slot, dim = 2, node.args[1]
        elif node.target == aten.take_along_dim.default:
            slot, dim = 1, node.args[2] if len(node.args) > 2 else None
        elif node.target == aten.embedding.default:
            if (
                nested_start is None
                and node.args[1].op == "placeholder"
                and not mutable
                and type(node.args[0].meta["val"].size(0)) is int
            ):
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
        prior = None
        # A nested graph can execute many times inside one transaction.
        # Its operands may differ from iteration to iteration.
        if (
            nested_start is None
            and mutable_inputs
            and type(dim) is int
            and isinstance(table, torch.Tensor)
            and type(table.size(dim)) is not int
        ):
            key = _index_key(index, frozen, positions, positions[node])
            if key is not None:
                prior = dynamic_spans.get(key)
                dynamic_spans.setdefault(key, count)
        sites[node] = count
        source, axis = (None, None) if mutable else _selector(index)
        with graph.inserting_before(node):
            checked = graph.call_function(
                _checked_index,
                (args[0], index, dim, source, axis, count),
                {} if prior is None else {"prior": prior},
            )
            checked.meta.update(index.meta)
            positions[checked] = positions[node]
        args[slot] = checked
        node.args = tuple(args)
        count += 1
    if count > start:
        graph.lint()
        program.recompile()
    return count - start, sites


def _scratch_write(node):
    """Trace a temporary write back to storage allocated by this replay."""
    aten = torch.ops.aten
    updates = (
        aten.zero_.default,
        aten.fill_.Scalar,
        aten.masked_fill_.Scalar,
        aten.add_.Tensor,
        aten.mul_.Tensor,
        aten.copy_.default,
        aten.detach_.default,
        aten.relu_.default,
        aten.hardtanh_.default,
        aten.hardswish_.default,
        aten.silu_.default,
        aten.dropout_.default,
        aten.index_add_.default,
        aten.scatter_add_.default,
    )
    if node.target not in updates:
        return False
    dest = node.args[0]
    # Each of these returns either new storage or an alias of its first operand.
    while isinstance(dest, torch.fx.Node) and dest.target in (
        *updates,
        aten.slice.Tensor,
        aten.select.int,
        aten.transpose.int,
        aten.permute.default,
        aten.unsqueeze.default,
        aten.squeeze.dim,
        aten.view.default,
        aten.flatten.using_ints,
        aten.reshape.default,
        aten.to.dtype_layout,
        aten.to.device,
        aten.to.dtype,
    ):
        dest = dest.args[0]
    return isinstance(dest, torch.fx.Node) and dest.target in (
        aten.add.Tensor,
        aten.mul.Tensor,
        aten.new_zeros.default,
        aten.clone.default,
        aten.lift_fresh_copy.default,
        aten.triu.default,
        aten.tril.default,
        aten.full.default,
        aten.zeros.default,
        aten.zeros_like.default,
        aten.ones.default,
        aten.batch_norm.default,
        aten.conv2d.default,
        aten.linear.default,
        aten.matmul.default,
        aten.mm.default,
        aten.bmm.default,
        aten.mean.dim,
        aten.adaptive_avg_pool2d.default,
    )


class ReplayState:
    """Install guards once. Keep values and backups local to each invocation."""

    def __init__(self, program, mutable_inputs, writes, journal, *, nested=()):
        self.mutable_inputs = mutable_inputs
        self.journal = journal
        self.checked_indices, sites = _guard_indices(program, mutable_inputs)
        for part in nested:
            count, _ = _guard_indices(part, nested_start=self.checked_indices)
            self.checked_indices += count
        views = set()
        layouts = set()
        self._commits = _commit_plan(
            program.graph, writes, sites, journal, views, layouts
        )
        if self.journal:
            require(
                self._commits and set(self._commits) == set(mutable_inputs),
                "Journal requires isolated writes with proven coordinates",
            )
            nodes = (node for part in (program, *nested) for node in part.graph.nodes)
            for node in nodes:
                if node not in writes and getattr(
                    getattr(node.target, "_schema", None), "is_mutable", False
                ):
                    require(
                        _scratch_write(node),
                        f"Unknown mutation in journal replay at {node.target} on {node.args[0]}",
                    )
        changed = False
        if self._commits and (self.journal or _SLICE_WRITES):
            changed = True
            for node in layouts:
                node.target = _state_view
            for node in writes:
                if node in views:
                    with program.graph.inserting_before(node):
                        dest = node.args[0]
                        saved = program.graph.call_function(_save_view, (dest,))
                        saved.meta.update(dest.meta)
                    node.args = (saved, *node.args[1:])
                    continue
                if node.target == torch.ops.aten.index_put_.default:
                    continue  # _checked_advanced snapshots immediately before this write.
                if node.target != torch.ops.aten.index_copy_.default:
                    # Keep native duplicate-index semantics and any alpha
                    # keyword. A consecutive range is still an addition.
                    with program.graph.inserting_before(node):
                        dest = node.args[0]
                        saved = program.graph.call_function(
                            _save_rows, (dest, sites[node])
                        )
                        saved.meta.update(dest.meta)
                    node.args = (saved, *node.args[1:])
                    continue
                node.target = _write_rows
                node.args = (*node.args, sites[node])

        # Keep the original ATen schema until mutation and alias analysis finish.
        for node in program.graph.nodes:
            if node in writes and node.target in (
                torch.ops.aten.put_.default,
                torch.ops.aten.masked_scatter_.default,
            ):
                node.kwargs = dict(
                    node.kwargs,
                    masked=node.target == torch.ops.aten.masked_scatter_.default,
                )
                node.target = _compact_write
                changed = True
            if node.target in (
                torch.ops.aten.index_reduce.default,
                torch.ops.aten.index_reduce_.default,
            ):
                node.kwargs = dict(
                    node.kwargs,
                    inplace=node.target == torch.ops.aten.index_reduce_.default,
                )
                node.target = _index_reduce
                changed = True
        if changed:
            program.recompile()

    def run(self, program, args, staged, undo=None):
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
        if undo is not None and self.journal:
            # Keep just the affected spans until every graph has succeeded.
            undo.extend(spans.saved)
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
                if undo is not None:
                    undo.append((dest, dest.clone()))
                dest.copy_(src)
            torch.mps.synchronize()
        return result
