"""Capture device copies, fills and fixed graphs with native event dependencies."""

import torch

from .graph import CUDAGraph, _queue
from .runtime import Unsupported


def _span(t):
    if not (
        type(t) is torch.Tensor
        and t.is_mps
        and t.layout == torch.strided
        and t.is_contiguous()
        and not t.requires_grad
        and t.numel()
        and not (t.is_conj() or t.is_neg())
    ):
        raise Unsupported("Command views require dense MPS storage")
    size = t.element_size()
    begin = t.storage_offset() * size
    return (
        t.untyped_storage().data_ptr(),
        begin,
        begin + t.numel() * size,
        tuple(t.shape),
        t.dtype,
    )


def _overlaps(a, b):
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


class CommandGraph:
    """Explicitly record an ordered device program, then submit without host waits.

    Cross-queue read/write conflicts are ordered by insertion. Independent work
    can run on separate queues. Pass producer events and order consumers after
    replay's completion event. Use reset() to drain and release references.
    Submission failures drain queues but cannot undo already submitted commands.
    """

    def __init__(self, stream=None):
        self._root = _queue(stream)
        if self._root is None:
            raise Unsupported("Command capture requires native streams")
        self._commands = []
        self._pending = None

    def _add(self, stream, kind, payload, reads, writes):
        if self._pending is not None:
            raise Unsupported("Reset the submitted program before recording")
        queue = self._root if stream is None else self._root.pool.validate(stream)
        queue.check()
        spans = [
            (t, _span(t), write)
            for write, buffers in ((False, reads), (True, writes))
            for t in buffers
        ]
        deps = []
        for i, (other, _, _, old, _) in enumerate(self._commands):
            if other is not queue and any(
                (w or v) and _overlaps(a, b) for _, a, w in spans for _, b, v in old
            ):
                deps.append(i)
        self._commands.append((queue, kind, payload, spans, tuple(deps)))
        return self

    def copy(self, dst, src, *, stream=None):
        a, b = _span(dst), _span(src)
        if a[3:] != b[3:] or _overlaps(a, b):
            raise Unsupported("Expected matching disjoint device ranges")
        return self._add(stream, "copy", (dst, src), (src,), (dst,))

    def zero(self, dst, *, stream=None):
        return self._add(stream, "zero", dst, (), (dst,))

    def select(self, dst, predicate, yes, no, *, stream=None):
        """Select already computed device data without a host predicate read."""
        a, b, c = map(_span, (dst, yes, no))
        _span(predicate)
        if (
            predicate.dtype != torch.bool
            or predicate.shape not in ((), dst.shape)
            or not a[3:] == b[3:] == c[3:]
            or any(_overlaps(a, _span(t)) for t in (predicate, yes, no))
        ):
            raise Unsupported("Expected disjoint output and matching select inputs")
        return self._add(
            stream, "select", (dst, predicate, yes, no), (predicate, yes, no), (dst,)
        )

    def launch(self, graph, *, stream=None, writes=()):
        """Record a fixed ATen program and declare every mutated external tensor."""
        if (
            type(graph) is not CUDAGraph
            or graph._backend != "aten"
            or graph._capture is None
        ):
            raise Unsupported("Expected an ATen graph")
        graph._check()
        cap = graph._capture
        if cap.random or cap.guards or cap.bounds:
            raise Unsupported("Expected deterministic fixed ATen commands")
        graph._check_writes(cap, writes)
        return self._add(
            stream,
            "launch",
            (graph, cap, writes),
            [cap.bindings[p][0] for p in cap.external],
            (*cap.destinations, *writes),
        )

    @property
    def dependencies(self):
        return tuple(op[-1] for op in self._commands)

    def replay(self, *, wait_for=()):
        root = self._root
        root.check()
        if torch.is_grad_enabled() or not self._commands or type(wait_for) is not tuple:
            raise Unsupported("Expected an inference program and producer tuple")
        for event in wait_for:
            if root.pool.event(event).marker is None:
                raise Unsupported("Record producer events before replay")
        producers = list(wait_for)
        if self._pending is not None:
            producers.append(self._pending)
        for q, kind, payload, spans, _ in self._commands:
            root.pool.validate(q)
            if any(_span(t) != s for t, s, _ in spans):
                raise Unsupported("Captured command binding changed")
            if kind == "launch":
                graph, cap, writes = payload
                graph._check()
                if graph._capture is not cap or (
                    graph._pending is not None and graph._pending.pool is not root.pool
                ):
                    raise Unsupported("Captured launch was reset or moved")
                graph._check_writes(cap, writes)
                cap.verify(replay=True)
                # An earlier command may write this subgraph's inputs before
                # its own replay_async gets to wait for the preceding launch.
                if graph._pending is not None:
                    producers.append(graph._pending)
        signals = []
        queues = set()
        try:
            for q, kind, payload, _, deps in self._commands:
                if q not in queues:
                    queues.add(q)
                    for event in producers:
                        if event.queue is not q:
                            q.wait_event(event)
                for index in deps:
                    q.wait_event(signals[index])
                if kind == "launch":
                    signal = payload[0].replay_async(q, writes=payload[2])
                else:
                    with q.select():
                        if kind == "zero":
                            payload.zero_()
                        elif kind == "select":
                            dst, predicate, yes, no = payload
                            torch.where(predicate, yes, no, out=dst)
                        else:
                            payload[0].copy_(payload[1])
                        signal = q.record_event()
                signals.append(signal)
            for q in queues:
                if q is not root:
                    root.wait_stream(q)
            self._pending = root.record_event()
            return root.record_event()
        except BaseException:
            for q in queues:
                q.synchronize()
            raise

    def reset(self):
        self._root.check()
        if self._pending is not None:
            self._pending.synchronize()
            self._pending = None
        self._commands.clear()
