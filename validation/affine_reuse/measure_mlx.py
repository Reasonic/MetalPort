"""Compare reuse schedules on the same MLX BF16 data and 4-bit checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import mlx.core as mx
import numpy as np

from .weights import Checkpoint
from metalport.mlx_q4_experts import _ordered, try_routed_q4_swiglu

Q = dict(group_size=64, bits=4, mode="affine")


def load(data):
    w, s, b = data
    return mx.array(w), mx.array(s).view(mx.bfloat16), mx.array(b).view(mx.bfloat16)


def join(a, b):
    return tuple(mx.concatenate(pair, axis=-2) for pair in zip(a, b, strict=True))


def dense(x, qkv, z, both):
    if both is None:
        return tuple(mx.quantized_matmul(x, *p, **Q) for p in (qkv, z))
    out = mx.quantized_matmul(x, *both, **Q)
    return tuple(mx.split(out, [qkv[0].shape[0]], axis=-1))


def expert(x, routes, gate, up, down, both, group):
    ids = routes.reshape(-1)
    top = routes.shape[-1]
    if group:
        order = mx.argsort(ids)
        ids = ids[order]
        inp = x[order // top][:, None, :]
        lhs = None
    else:
        inp = x[:, None, :]
        lhs = mx.arange(ids.size, dtype=mx.uint32) // top

    def project(p):
        return mx.gather_qmm(
            inp, *p, lhs_indices=lhs, rhs_indices=ids, sorted_indices=group, **Q
        )

    if both is None:
        g, u = project(gate), project(up)
    else:
        g, u = mx.split(project(both), 2, axis=-1)
    h = (g * mx.sigmoid(g)) * u
    y = mx.gather_qmm(h, *down, rhs_indices=ids, sorted_indices=group, **Q)
    if group:
        y = y[mx.argsort(order)]
    return (y.reshape(*routes.shape, -1),)


def digest(ys):
    acc = hashlib.sha256()
    for y in ys:
        assert y.dtype == mx.bfloat16
        raw = np.asarray(y.view(mx.uint16))
        assert ((raw & 0x7F80) != 0x7F80).all()
        acc.update(raw.tobytes())
    return acc.hexdigest()


def timed(call, repeat):
    mx.synchronize()
    start = time.perf_counter_ns()
    for _ in range(repeat):
        ys = call()
        mx.eval(*ys)
    mx.synchronize()
    return (time.perf_counter_ns() - start) / (repeat * 1e6), digest(ys)


def pair(a, b, repeat):
    _, ref = timed(a, 1)
    _, candidate = timed(b, 1)
    if candidate != ref:
        return dict(exact=False, output=ref, candidate=candidate)
    ts = [[], []]
    for i in range(12):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            t, key = timed((a, b)[j], repeat)
            assert key == ref
            ts[j].append(t)
    ctrl, test = map(median, ts)
    return dict(
        exact=True,
        output=ref,
        control_ms=ctrl,
        reuse_ms=test,
        speedup=ctrl / test,
        wins=sum(y < x for x, y in zip(*ts, strict=True)),
        times_ms=ts,
        repeat=repeat,
    )


def main(args):
    assert mx.default_device() == mx.gpu
    if args.paired:
        args.dispatch = True
    args.ordered |= args.dispatch
    c = Checkpoint(args.directory, args.layer)
    results = dict(
        layer=args.layer, mlx=mx.__version__, hashes=c.hashes, rows=[], setup={}
    )
    if args.paired:
        results.update(
            baseline="unordered" if args.unordered_control else "ordered",
            candidate="paired",
            hardware=mx.device_info()["device_name"],
        )
    for moe in (True,) if args.ordered else (False, True):
        if moe:
            a, b, down = (
                load(c.read(f"mlp.switch_mlp.{k}_proj")) for k in ("gate", "up", "down")
            )
            mx.eval(*down)
        else:
            a, b = (load(c.read(f"linear_attn.in_proj_{k}")) for k in ("qkv", "z"))
        mx.eval(*a, *b)
        start = time.perf_counter_ns()
        ab = () if args.ordered else join(a, b)
        if ab:
            mx.eval(*ab)
        results["setup"]["gate_up" if moe else "qkv_z"] = dict(
            ms=(time.perf_counter_ns() - start) / 1e6, bytes=sum(t.nbytes for t in ab)
        )
        for n in (
            (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
            if args.ordered
            else (1, 4, 8, 32, 128, 512, 2048)
        ):
            x = mx.array(c.inputs(n, a[0].shape[-1] * 8)).astype(mx.bfloat16)
            mx.eval(x)
            meta = dict(n=n, x=digest((x,)))
            if moe:
                rng = np.random.default_rng(131 + n)
                ids = np.stack(
                    [rng.choice(a[0].shape[0], 8, replace=False) for _ in range(n)]
                ).astype(np.uint32)
                if args.skew:
                    # Three quarters of each token's slots come from 16 hot experts.
                    ids = np.stack(
                        [
                            np.r_[
                                rng.choice(16, 6, replace=False),
                                16 + rng.choice(a[0].shape[0] - 16, 2, replace=False),
                            ]
                            for _ in range(n)
                        ]
                    ).astype(np.uint32)
                routes = mx.array(ids)
                mx.eval(routes)
                meta.update(
                    routes=hashlib.sha256(ids).hexdigest(),
                    unique=int(len(np.unique(ids))),
                )

                def call(both=None, group=False):
                    return expert(x, routes, a, b, down, both, group)

                cases = [
                    ("gate_up", call, lambda: call(ab)),
                    ("group", call, lambda: call(group=True)),
                    ("group_gate_up", lambda: call(group=True), lambda: call(ab, True)),
                ]
                if args.ordered:
                    cases = [
                        (
                            "order_only",
                            call,
                            lambda: (_ordered(x, routes, a, b, down, True),),
                        )
                    ]
                if args.dispatch:

                    def dispatch(paired=False):
                        result = try_routed_q4_swiglu(
                            x, routes, a, b, down, paired=paired
                        )
                        return call() if result is None else (result,)

                    cases = [("skew" if args.skew else "uniform", call, dispatch)]
                    if args.paired:
                        from metalport.mlx_q4_pairs import eligible

                        meta["paired"] = eligible(
                            mx,
                            ids.size,
                            a[0].shape[0],
                            x.shape[-1],
                            a[0].shape[1],
                            down[0].shape[1],
                        )
                        control = call if args.unordered_control else dispatch
                        cases = [(cases[0][0], control, lambda: dispatch(True))]
                    meta["reordered"] = bool(ids.size >= 256)
            else:
                cases = [
                    ("qkv_z", lambda: dense(x, a, b, None), lambda: dense(x, a, b, ab))
                ]
            for name, control, candidate in cases:
                r = pair(control, candidate, 3 if n <= 32 else 1)
                print(
                    name,
                    n,
                    r.get("speedup", "changed output"),
                    r.get("wins"),
                    flush=True,
                )
                results["rows"].append(dict(name=name, **meta, **r))
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--ordered", action="store_true")
    p.add_argument("--dispatch", action="store_true")
    p.add_argument(
        "--paired", action="store_true", help="Compare existing reuse to paired Metal"
    )
    p.add_argument("--skew", action="store_true")
    p.add_argument(
        "--unordered-control",
        action="store_true",
        help="Use unordered MLX gathers as the paired run's control",
    )
    if not __debug__:
        raise RuntimeError("Assertions required")
    args = p.parse_args()
    if args.unordered_control and not args.paired:
        p.error("--unordered-control requires --paired")
    main(args)
