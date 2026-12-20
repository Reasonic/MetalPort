"""Thread-local commit boundary for synchronous dynamic replay."""

from contextlib import contextmanager
from threading import get_ident, local

import torch

from .graph_ops import require

_local = local()


def current():
    return getattr(_local, "group", None)


class _Group:
    def __init__(self):
        self.rng = torch.mps.get_rng_state()
        self.graphs = {}
        self.writes = []
        self.failed = False

    def run(self, graph, args):
        require(not self.failed, "Replay transaction already aborted")
        try:
            require(graph.thread == get_ident(), "Replay on the capture thread")
            self.graphs.setdefault(graph, (graph.replays, graph._rng_state))
            return graph._execute(args, self.writes)
        except BaseException:
            # A caught exception inside the block must not commit earlier steps.
            self.failed = True
            raise

    def restore(self):
        try:
            # Later graphs may have read and overwritten earlier graph results.
            for dest, backup in reversed(self.writes):
                dest.copy_(backup)
            if self.writes:
                torch.mps.synchronize()
        finally:
            for graph, (count, state) in self.graphs.items():
                graph.replays = count
                graph._rng_state = state
            torch.mps.set_rng_state(self.rng)


@contextmanager
def transaction():
    require(torch.is_inference_mode_enabled(), "Use torch.inference_mode()")
    require(current() is None, "Nested replay transactions are unsupported")
    group = _Group()
    _local.group = group
    try:
        yield
        require(not group.failed, "Replay transaction aborted")
    except BaseException:
        group.restore()
        raise
    finally:
        del _local.group
        group.writes.clear()
        group.graphs.clear()
