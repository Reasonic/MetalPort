"""Experimental control for comparisons against a fixed-size, unpadded batch.

The production decoder still processes one sequence. Here each row reuses
the projection and RMS reduction sizes of the batched full-prefix forward.
This is a numerical experiment, with no throughput or concurrency claims.
"""

from contextlib import contextmanager
from dataclasses import replace

import torch
from torch.nn import functional as F

from metalport import graph_alignment as ga


def _prefix_linear(batch, x, weight, bias=None):
    assert x.ndim == 3 and x.shape[0] == 1
    n = x.size(1)
    rows = F.pad(x, (0, 0, 0, n * (batch - 1)))
    return F.linear(rows, weight, bias)[:, :n].contiguous()


def _batched_linear(batch, x, weight, bias=None):
    assert x.ndim == 3 and x.shape[0] == 1
    return F.linear(_repeat(batch, x), weight, bias)[:1].contiguous()


def _prefix_mean(batch, x, dims, keepdim, *, dtype=None):
    n = x.size(1)
    rows = F.pad(x, (0, 0, 0, n * (batch - 1)))
    return rows.mean(dims, keepdim, dtype=dtype)[:, :n].contiguous()


def _step_mean(batch, mask, x, dims, keepdim, *, dtype=None):
    rows = ga._rows(x, batch * mask.size(-1))
    return rows.mean(dims, keepdim, dtype=dtype)[:, -1:, :].contiguous()


def _repeat(batch, x):
    assert x.shape[0] == 1
    return x.expand(batch, *x.shape[1:]).contiguous()


def _prefix_mm(batch, x, y):
    return torch.matmul(_repeat(batch, x), _repeat(batch, y))[:1].contiguous()


def _prefix_sm(batch, x, dim, dtype=None):
    return torch.softmax(_repeat(batch, x), dim, dtype=dtype)[:1].contiguous()


def _step_linear(batch, mask, x, w, bias=None):
    rows = ga._rows(x, mask.size(-1))
    return F.linear(_repeat(batch, rows), w, bias)[:1, -1:, :].contiguous()


def _step_mm(batch, mask, x, y):
    rows = ga._rows(x, mask.size(-1))
    return _prefix_mm(batch, rows, y)[..., -1:, :].contiguous()


def _step_sm(batch, mask, x, dim, dtype=None):
    rows = ga._rows(x, mask.size(-1))
    return _prefix_sm(batch, rows, dim, dtype=dtype)[..., -1:, :].contiguous()


def _attention_changes(step, batch, limit):
    # Test eager attention with the batched storage layout on the GPU.
    for node in step.graph.nodes:
        if node.target is _step_mm:
            _, h, _, d = node.args[2].meta["val"].shape
            break
    else:
        raise ValueError("Expected eager attention products")
    events = set()
    rng = torch.Generator().manual_seed(238194)
    q, k, v = ga._probe((3, batch, h, limit, d), rng)
    bias = torch.zeros(limit, limit, device="mps", dtype=torch.float32)
    bias.masked_fill_(torch.ones_like(bias).triu(1).bool(), -torch.inf)
    last = None
    for n in range(1, limit + 1):
        a, b, c = (t[..., :n, :].contiguous() for t in (q, k, v))
        weights = ((a @ b.transpose(-1, -2)) * (d**-0.5) + bias[:n, :n]).softmax(-1)
        result = weights @ c
        if last is not None and not torch.equal(result[..., :-1, :], last):
            events.add(n)
        last = result
    return events


@contextmanager
def preserve_batch(plan, batch, limit, expand_attention=False):
    """Use only on a private plan, starting with a fresh prefill."""
    assert 1 <= batch and 1 <= limit and batch * limit <= plan.capacity
    if batch == 1:
        yield
        return
    first = plan._prefill.program
    step = plan._decode.program
    original = plan.alignment
    edits = []

    def change(node, target, args):
        edits.append((node, node.target, node.args))
        node.target = target
        node.args = args

    try:
        # Row counts in the captured projection calibration span all
        # products of batch size and context length needed by this trial.
        tables = set()
        mask_arg = [node for node in step.graph.nodes if node.op == "placeholder"][2]
        for node in step.graph.nodes:
            if node.target is ga._linear:
                table = node.args[0]
                assert table.target is ga._width
                tables.add(table)
                if expand_attention:
                    change(node, _step_linear, (batch, mask_arg, *node.args[1:]))
            elif expand_attention and node.target is ga._matmul:
                change(node, _step_mm, (batch, mask_arg, *node.args[1:]))
            elif expand_attention and node.target is ga._softmax:
                change(node, _step_sm, (batch, mask_arg, *node.args[1:]))
            elif node.target is ga._mean:
                change(node, _step_mean, (batch, *node.args))
            elif node.target is ga._addmm:
                raise ValueError("This probe supports linear projections only")
        assert tables
        for table in tables:
            mask, sizes = table.args
            change(
                table,
                ga._width,
                (mask, tuple(sizes[i * batch] for i in range(limit + 1))),
            )
        for node in first.graph.nodes:
            if node.target == torch.ops.aten.linear.default:
                change(
                    node,
                    _batched_linear if expand_attention else _prefix_linear,
                    (batch, *node.args),
                )
            elif (
                expand_attention
                and node.target == torch.ops.aten.matmul.default
                and node.args[0].meta["val"].ndim == 4
            ):
                change(node, _prefix_mm, (batch, *node.args))
            elif expand_attention and node.target == torch.ops.aten.softmax.int:
                change(node, _prefix_sm, (batch, *node.args))
            elif node.target == torch.ops.aten.mean.dim:
                args = node.args
                assert (
                    len(args) == 3 and args[2] is True and list(args[1]) in ([-1], [2])
                )
                assert args[0].meta["val"].ndim == 3
                change(node, _prefix_mean, (batch, *args))
        events = set(original.refresh)
        if expand_attention:
            events.update(_attention_changes(step, batch, limit))
        events.update((n + batch - 1) // batch for n in original.refresh)
        plan.alignment = replace(original, refresh=tuple(sorted(events)))
        first.recompile()
        step.recompile()
        yield
    finally:
        for node, target, args in reversed(edits):
            node.target = target
            node.args = args
        plan.alignment = original
        first.recompile()
        step.recompile()
