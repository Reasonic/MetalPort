"""Match a causal prefill's reduction order during incremental MPS replay.

The shape of a product can change which MPS kernel executes. Calibrate
per captured projection layout, using the same input row at every width.
For attention, compare the earlier rows before and after a masked append.
The resulting plan depends on the device, dtype and operations, never on
a reference token or on the user's prompt.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .graph_ops import require


@dataclass(frozen=True)
class Alignment:
    refresh: tuple[int, ...]
    projections: int
    attention_sites: int
    reduced_lengths: int


def _rows(x, count):
    if count == 1:
        return x
    return F.pad(x, (0, 0, count - 1, 0))


def _linear(width, x, weight, bias=None):
    rows = _rows(x, width)
    return F.linear(rows, weight, bias)[..., -1:, :].contiguous()


def _addmm(width, bias, x, weight):
    rows = _rows(x, width)
    return torch.addmm(bias, rows, weight)[-1:, :].contiguous()


def _matmul(width, x, y):
    return (_rows(x, width) @ y)[..., -1:, :].contiguous()


def _baddbmm(width, bias, q, key, **kwargs):
    y = torch.baddbmm(bias, _rows(q, width), key, **kwargs)
    return y[:, -1:, :].contiguous()


def _bmm(width, x, y):
    return torch.bmm(_rows(x, width), y)[:, -1:, :].contiguous()


def _softmax(width, x, dim, dtype=None):
    y = torch.softmax(_rows(x, width), dim, dtype=dtype)
    return y[..., -1:, :].contiguous()


def _mean(mask, x, dims, keepdim, *, dtype=None):
    # RMS normalization can also select a distinct reduction for one row.
    if x.ndim == 4:
        # Per-head query/key normalization uses token-major [B,N,H,D].
        rows = F.pad(x, (0, 0, 0, 0, mask.size(-1) - 1, 0))
        return rows.mean(dims, keepdim, dtype=dtype)[:, -1:, :, :].contiguous()
    y = torch.mean(_rows(x, mask.size(-1)), dims, keepdim, dtype=dtype)
    return y[..., -1:, :].contiguous()


def _sdpa(width, q, k, v, *args, **kwargs):
    # Reuse the actual mask. It broadcasts over the discarded dummy rows.
    q = _rows(q, width)
    out = F.scaled_dot_product_attention(q, k, v, *args, **kwargs)
    return out[..., -1:, :].contiguous()


def _probe(shape, generator):
    # Draw on a private CPU generator so capture preserves both global RNGs.
    return torch.randn(shape, generator=generator, dtype=torch.float32).to("mps")


def _projection(weight, bias, addmm, capacity, generator):
    width = weight.size(0 if addmm else 1)
    x = _probe((1, width), generator).expand(capacity, -1).contiguous()
    samples = []
    for n in range(1, capacity + 1):
        if addmm:
            y = torch.addmm(bias, x[:n], weight)
        else:
            y = F.linear(x[None, :n], weight, bias)[0]
        # Copy the sample, otherwise every full vocabulary projection stays live.
        samples.append(y[-1, :1024].clone())
    values = torch.stack(samples).cpu()
    require(bool(torch.isfinite(values).all()), "Nonfinite projection calibration")
    # Return the first equivalent width. The first activation of each new
    # regime is also a possible invalidation of all earlier cache entries.
    seen = {}
    return (
        0,
        *(
            seen.setdefault(tuple(row.tolist()), n)
            for n, row in enumerate(values.view(torch.int32), 1)
        ),
    )


def _mean_changes(shape, capacity, generator):
    """Find reductions whose previous rows change when the input grows.

    Compare independent rows. A single repeated vector can round identically
    under different reduction trees and hide a transition.
    """
    sample = _probe((1, capacity, *shape), generator).square()
    last = None
    events = []
    for n in range(1, capacity + 1):
        current = sample[:, :n].mean(-1, keepdim=True)
        if last is not None:
            events.append((current[:, :-1] != last).any())
        last = current
    # With only one previous row to compare, keep the first append conservative.
    return {2} | {
        n for n, changed in enumerate(torch.stack(events).tolist(), 2) if changed
    }


def _attention_probe(heads, dim, native, capacity, generator, groups, flat):
    q, k, v = _probe((3, 1, heads, capacity, dim), generator)
    k, v = k[:, :groups], v[:, :groups]
    mask = torch.zeros(capacity, capacity, device="mps", dtype=q.dtype)
    mask.masked_fill_(torch.ones_like(mask).triu(1).bool(), -torch.inf)
    changes = []
    last = None
    matches = []
    # This is only a candidate. A smaller query matrix is accepted for a
    # length only when all its output rows match the full causal calculation.
    tile = 32
    for n in range(1, capacity + 1):
        a, b, c = (t[..., :n, :].contiguous() for t in (q, k, v))
        bias = k[0, :, None, :n, 0].contiguous() if flat else None

        def compute(x, causal):
            visible = mask[n - x.size(-2) : n, :n]
            if native:
                return F.scaled_dot_product_attention(
                    x,
                    b,
                    c,
                    is_causal=causal,
                    enable_gqa=groups != heads,
                    attn_mask=None if causal else visible[None, None],
                )
            if flat:
                scores = torch.baddbmm(
                    bias, x[0], b[0].transpose(-2, -1), alpha=dim**-0.5
                )
                weights = (scores[None] + visible).softmax(-1)
                return torch.bmm(weights[0], c[0])[None]
            scores = (x @ b.transpose(-2, -1)) * (dim**-0.5)
            return (scores + visible).softmax(-1) @ c

        out = compute(a, True)
        # Near a tile boundary, an isolated equality may not generalize
        # to other inputs. Only try it when it halves the row count.
        if n >= 2 * tile:
            reduced = compute(a[..., -tile:, :].contiguous(), False)
            matches.append((reduced == out[..., -tile:, :]).all())
        if last is not None:
            changes.append((last != out[..., :-1, :]).any())
        last = out
    refresh = {
        i for i, changed in enumerate(torch.stack(changes).tolist(), 2) if changed
    }
    widths = list(range(capacity + 1))
    if matches:
        for i, match in enumerate(torch.stack(matches).tolist(), 2 * tile):
            if match:
                widths[i] = tile
    return refresh, tuple(widths)


def _attention(heads, dim, native, capacity, generator, groups, flat):
    refresh, widths = _attention_probe(
        heads, dim, native, capacity, generator, groups, flat
    )
    if native:
        # A single random probe can round identically on both sides of an
        # SDPA kernel transition. Probe independently of projection order,
        # preserving the caller's generator for subsequent normalization.
        # A reduced query tile is safe only if every probe agrees.
        for seed in (786520, 238194):
            probe = torch.Generator(device="cpu").manual_seed(seed)
            extra, candidates = _attention_probe(
                heads, dim, native, capacity, probe, groups, flat
            )
            refresh.update(extra)
            widths = tuple(map(max, widths, candidates))
    return refresh, widths


def _width(mask, table):
    return table[mask.size(-1)]


def _parameter(program, node):
    require(
        isinstance(node, torch.fx.Node) and node.op == "get_attr",
        "Expected a fixed decoder projection parameter",
    )
    value = program
    for name in node.target.split("."):
        value = getattr(value, name)
    require(
        isinstance(value, torch.Tensor)
        and value.dtype == torch.float32
        and value.is_mps,
        "Expected FP32 MPS projection parameters",
    )
    return value


def align_decode(program, capacity, heads, dim, depth):
    """Specialize only the single-row graph of an owned causal cache."""
    graph = program.graph
    mask = [node for node in graph.nodes if node.op == "placeholder"][2]
    aten = torch.ops.aten
    generator = torch.Generator().manual_seed(238194)
    schedules = {}
    attention = []
    changes = set()
    reductions = set()
    groups = heads
    projections = native = softmax = products = biased = flat = 0
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        args = node.args
        if node.target in (aten.linear.default, aten.addmm.default):
            add = node.target == aten.addmm.default
            require(
                not node.kwargs and len(args) in ((3,) if add else (2, 3)),
                "Unsupported projection coefficients",
            )
            x = args[int(add)].meta["val"]
            require(
                x.ndim in (2, 3) and x.numel() == x.size(-1),
                "Expected one token per decoder projection",
            )
            weight = _parameter(program, args[2 if add else 1])
            bias_arg = args[0] if add else args[2] if len(args) == 3 else None
            bias = _parameter(program, bias_arg) if bias_arg is not None else None
            require(
                weight.ndim == 2 and (bias is None or bias.ndim == 1),
                "Expected matrix projection with optional vector bias",
            )
            key = (weight.shape, weight.stride(), bias is not None, add)
            if key not in schedules:
                sizes = _projection(weight, bias, add, capacity, generator)
                with graph.inserting_before(node):
                    schedules[key] = graph.call_function(_width, (mask, sizes))
                changes.update(
                    i for i in range(2, len(sizes)) if sizes[i] != sizes[i - 1]
                )
            node.target = _addmm if add else _linear
            node.args = (schedules[key], *args)
            projections += 1
        elif node.target in (aten.baddbmm.default, aten.bmm.default):
            add = node.target == aten.baddbmm.default
            x = args[int(add)].meta["val"]
            require(
                x.ndim == 3
                and x.shape[:2] == (heads, 1)
                and len(args) == 2 + int(add)
                and args[-1].meta["val"].ndim == 3,
                "Expected flattened attention product",
            )
            if add:
                require(
                    args[0].meta["val"].shape[:2] == (heads, 1),
                    "Expected broadcast key bias",
                )
                biased += 1
            else:
                flat += 1
            node.target = _baddbmm if add else _bmm
            attention.append(node)
        elif node.target == aten.mean.dim:
            x = args[0].meta["val"]
            if (
                x.ndim in (3, 4)
                and x.shape[:2] == (1, 1)
                and len(args) == 3
                and list(args[1]) in ([-1], [x.ndim - 1])
                and args[2] is True
            ):
                node.target = _mean
                node.args = (mask, *args)
                shape = tuple(x.shape[2:])
                require(
                    all(type(v) is int for v in shape),
                    "Expected fixed normalization dimensions",
                )
                reductions.add(shape)
        elif node.target in (
            aten.matmul.default,
            aten.softmax.int,
            aten.scaled_dot_product_attention.default,
        ):
            x = args[0].meta["val"]
            if x.ndim != 4:
                continue
            require(tuple(x.shape[:3]) == (1, heads, 1), "Unexpected attention rows")
            if node.target == aten.matmul.default:
                require(
                    len(args) == 2
                    and not node.kwargs
                    and args[1].meta["val"].ndim == 4,
                    "Expected batched attention product",
                )
                node.target = _matmul
                products += 1
            elif node.target == aten.softmax.int:
                require(args[1] in (-1, 3), "Expected softmax on the key axis")
                node.target = _softmax
                softmax += 1
            else:
                require(
                    len(args) >= 4
                    and args[3] is not None
                    and not (args[4] if len(args) > 4 else node.kwargs.get("dropout_p"))
                    and not (
                        args[5] if len(args) > 5 else node.kwargs.get("is_causal")
                    ),
                    "Expected explicit inference mask without dropout",
                )
                if node.kwargs.get("enable_gqa", False):
                    groups = args[1].meta["val"].size(1)
                node.target = _sdpa
                native += 1
            attention.append(node)
    require(
        projections
        and (native, softmax, products, biased, flat)
        in (
            (depth, 0, 0, 0, 0),
            (0, depth, 2 * depth, 0, 0),
            (0, depth, 0, depth, depth),
        ),
        "Expected uniform causal decoder blocks",
    )
    refresh, widths = _attention(
        heads, dim, bool(native), capacity, generator, groups, bool(flat)
    )
    changes.update(refresh)
    for size in sorted(reductions):
        changes.update(_mean_changes(size, capacity, generator))
    with graph.inserting_before(attention[0]):
        width = graph.call_function(_width, (mask, widths))
    for node in attention:
        node.args = (width, *node.args)
    graph.lint()
    program.recompile()
    return Alignment(
        tuple(sorted(changes)),
        projections,
        native + softmax,
        sum(v < i for i, v in enumerate(widths)),
    )
