"""Keep batched one-token BF16 reductions aligned with full-prefix MPS runs.

The inputs to this pass are private, unpadded decoder graphs. Calibrate with
synthetic values only. A schedule is specific to the batch size, operation
shapes and local PyTorch build. All inference operands keep their model dtype.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.nn import functional as F

from .graph_alignment import Alignment, _mean, _sdpa, _bmm, _baddbmm, _softmax
from .graph_ops import require


@dataclass(frozen=True)
class BFloatAlignment(Alignment):
    projection_boundaries: tuple[int, ...]
    tiles: tuple[int, ...]


def _context(mask):
    return mask.size(-1)


def _linear(n, limit, x, w, bias=None):
    # A one-token prefill already has exactly the reference shape.
    if n == 1:
        return F.linear(x, w, bias)
    b = x.size(0)
    rows = F.pad(x.reshape(b, -1), (0, 0, 0, max(0, limit - b)))
    result = F.linear(rows, w, bias)[:b]
    return result[:, None, :] if x.ndim == 3 else result


def _addmm(n, limit, bias, x, w):
    if n == 1:
        return torch.addmm(bias, x, w)
    b = x.size(0)
    rows = F.pad(x, (0, 0, 0, max(0, limit - b)))
    return torch.addmm(bias, rows, w)[:b]


def _head_mean(n, x, dims, keepdim, *, dtype=None):
    rows = F.pad(x, (0, 0, 0, 0, n - 1, 0))
    return rows.mean(dims, keepdim, dtype=dtype)[:, -1:, :, :].contiguous()


@lru_cache(maxsize=128)
def _boundaries(i, o, addmm, bias):
    """Expose small-matrix kernel changes even after rounding to BF16.

    A repeated half-vector dotted with opposite weight halves has zero
    exact sum. The residual preserves changes of accumulation order that
    ordinarily disappear under BF16 rounding. Check the initial 32 rows,
    then verify that the reduction stays stable through larger tile sizes.
    """
    g = torch.Generator(device="cpu").manual_seed(73191)

    def pair(n):
        return torch.randn(
            n, i // 2, generator=g, dtype=torch.bfloat16, device="cpu"
        ).to("mps")

    x0 = pair(1)
    w0 = pair(min(o, 512))
    x = torch.cat((x0, x0), 1).expand(128, -1).contiguous()
    w = torch.cat((w0, -w0), 1).repeat((o + 511) // 512, 1)[:o]
    if addmm:
        w = w.T.contiguous()
    z = torch.zeros(o, dtype=x.dtype, device=x.device) if bias else None
    samples = []
    for n in (*range(1, 33), 48, 64, 96, 128):
        y = torch.addmm(z, x[:n], w) if addmm else F.linear(x[None, :n], w, z)[0]
        samples.append(y[-1, :512].clone())
    values = torch.stack(samples).cpu()
    require(
        bool(values.isfinite().all()) and bool((values != 0).any()),
        "Inconclusive BF16 projection probe",
    )
    require(
        bool((values[32:] == values[31]).all()),
        "BF16 projection changes beyond the calibrated tile",
    )
    return tuple(
        i + 2 for i, t in enumerate((values[1:32] != values[:31]).any(1).tolist()) if t
    )


@lru_cache(maxsize=64)
def _changes(batch, heads, dim, cap, biased, norms):
    """Probe old rows in FP32 so final BF16 rounding cannot mask a transition."""
    g = torch.Generator(device="cpu").manual_seed(786520)

    def draw(*shape):
        return torch.randn(shape, generator=g, dtype=torch.float32, device="cpu").to(
            "mps"
        )

    events = set()

    def transitions(fn):
        old = None
        values = []
        for n in range(1, cap + 1):
            current = fn(n)
            if old is not None:
                values.append((current[:, :-1] != old).any())
            old = current
        events.update(
            n for n, test in enumerate(torch.stack(values).tolist(), 2) if test
        )

    for sizes in norms:
        sample = draw(batch, cap, *sizes).square()
        transitions(lambda n: sample[:, :n].contiguous().mean(-1, keepdim=True))
    q, k, v = draw(3, batch, heads, cap, dim)
    if biased:
        mask = torch.full(
            (cap, cap), -torch.inf, device="mps", dtype=torch.float32
        ).triu(1)
        bias = draw(batch * heads, 1, cap)

    def attend(n):
        a, b, c = (t[..., :n, :].contiguous() for t in (q, k, v))
        if biased:
            x, y, z = (t.flatten(0, 1) for t in (a, b, c))
            logits = torch.baddbmm(
                bias[..., :n].contiguous(), x, y.transpose(1, 2), alpha=dim**-0.5
            )
            weights = (logits.view(batch, heads, n, n) + mask[:n, :n]).softmax(-1)
            result = torch.bmm(weights.flatten(0, 1), z).view(batch, heads, n, dim)
        else:
            result = F.scaled_dot_product_attention(a, b, c, is_causal=True)
        return result.transpose(1, 2)

    transitions(attend)
    return frozenset(events)


def _projection(args, add):
    x = args[int(add)].meta["val"]
    param = args[2 if add else 1]
    require(
        isinstance(param, torch.fx.Node) and param.op == "get_attr",
        "Expected fixed BF16 weights",
    )
    w = param.meta["val"]
    bias = args[0] if add else args[2] if len(args) == 3 else None
    require(
        w.ndim == 2 and w.dtype == torch.bfloat16 and w.is_contiguous(),
        "Expected a fixed contiguous BF16 decoder matrix",
    )
    require(
        bias is None
        or (
            isinstance(bias, torch.fx.Node)
            and bias.op == "get_attr"
            and bias.meta["val"].ndim == 1
        ),
        "Expected a projection bias vector",
    )
    require(
        x.ndim in (2, 3) and (x.ndim == 2 or x.size(1) == 1),
        "Expected one token per batch row",
    )
    i, o = w.shape if add else w.shape[::-1]
    require(i >= 2 and not i % 2, "Expected even BF16 projection channels")
    return _boundaries(i, o, add, bias is not None)


def align_bfloat(program, capacity, heads, dim, depth, max_batch):
    graph = program.graph
    mask = [n for n in graph.nodes if n.op == "placeholder"][2]
    aten = torch.ops.aten
    projections = sdpa = biased = flat = softmax = 0
    norms = set()
    boundaries = set()
    tiles = set()
    with graph.inserting_after(mask):
        width = graph.call_function(_context, (mask,))
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        args = node.args
        if node.target in (aten.linear.default, aten.addmm.default):
            add = node.target == aten.addmm.default
            require(
                not node.kwargs and len(args) in ((3,) if add else (2, 3)),
                "Unsupported matrix coefficients",
            )
            changes = _projection(args, add)
            boundaries.update(changes)
            projections += 1
            node.target = _addmm if add else _linear
            # Using the precise first matching row count can leave a
            # partial tile. Round up to a complete power-of-two tile.
            tile = max(16, 1 << (max(changes, default=16) - 1).bit_length())
            tiles.add(tile)
            node.args = (width, tile, *args)
        elif node.target == aten.scaled_dot_product_attention.default:
            require(
                len(args) >= 4
                and args[3] is not None
                and not (args[4] if len(args) > 4 else node.kwargs.get("dropout_p"))
                and not (args[5] if len(args) > 5 else node.kwargs.get("is_causal")),
                "Expected explicit inference mask without dropout",
            )
            sdpa += 1
            node.target = _sdpa
            node.args = (width, *args)
        elif node.target in (aten.baddbmm.default, aten.bmm.default):
            add = node.target == aten.baddbmm.default
            x = args[int(add)].meta["val"]
            require(
                x.ndim == 3 and x.shape[1] == 1 and len(args) == 2 + int(add),
                "Expected flattened attention products",
            )
            if add:
                require(
                    args[0].meta["val"].shape[1] == 1, "Expected broadcast key bias"
                )
                biased += 1
            else:
                flat += 1
            node.target = _baddbmm if add else _bmm
            node.args = (width, *args)
        elif node.target == aten.softmax.int and args[0].meta["val"].ndim == 4:
            require(args[1] in (-1, 3), "Expected key-axis softmax")
            softmax += 1
            node.target = _softmax
            node.args = (width, *args)
        elif node.target == aten.mean.dim:
            x = args[0].meta["val"]
            if (
                x.ndim in (3, 4)
                and len(args) == 3
                and args[2] is True
                and list(args[1]) in ([-1], [x.ndim - 1])
            ):
                shape = tuple(x.shape[2:])
                require(
                    x.size(1) == 1 and all(type(v) is int for v in shape),
                    "Expected token-major RMS normalization",
                )
                norms.add(shape)
                node.target = _mean if x.ndim == 3 else _head_mean
                node.args = (mask if x.ndim == 3 else width, *args)
    require(
        projections
        and (sdpa, biased, flat, softmax)
        in ((depth, 0, 0, 0), (0, depth, depth, depth)),
        "Expected native SDPA or broadcast-bias BF16 attention in every block",
    )
    graph.lint()
    program.recompile()
    schedules = []
    for b in range(1, max_batch + 1):
        events = set(
            _changes(b, heads, dim, capacity, bool(biased), tuple(sorted(norms)))
        )
        # Before the first complete tile a row's position can change the
        # reduction even between adjacent shapes that give the same result
        # on a repeated input. Preserve all real rows through the transition.
        # After this point a complete tile suffices for each projection.
        events.update(range(2, (max(tiles) + b - 1) // b + 1))
        schedules.append(tuple(sorted(n for n in events if 1 < n <= capacity)))
    return tuple(
        BFloatAlignment(
            changes,
            projections,
            sdpa + biased,
            0,
            tuple(sorted(boundaries)),
            tuple(sorted(tiles)),
        )
        for changes in schedules
    )
