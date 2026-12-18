"""Check a sample of alternate integer and double instantiations via CuPy."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch

import metalport
from benchmarks.field.corpus import LOCK, cases, source
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler


def samples(n):
    i = torch.randint(-16, 17, (n,), dtype=torch.int32)
    yield 32, "int", [n, i, i.clone(), torch.zeros_like(i)], {3: i.square()}
    yield 119, "int", [n, 7, i], {2: torch.arange(n, dtype=i.dtype) + 7}
    yield 188, "int", [i, -17, n], {0: torch.full_like(i, -17)}
    x = torch.randn(n, dtype=torch.float64)
    y = torch.rand(n, dtype=torch.float64) + 0.1
    z = torch.zeros_like(x)
    yield 1, "double", [n, x, z, 0.5], {2: torch.where(x > 0, x, (x.exp() - 1) * 0.5)}
    yield (
        66,
        "double",
        [1.25, 0.125, n, z],
        {3: 1.25 + torch.arange(n, dtype=x.dtype) * 0.125},
    )
    yield 141, "double", [n, x, z], {2: x.tanh()}
    yield 148, "double", [n, y, 3.125, z], {3: y.pow(3.125)}
    yield 168, "double", [n, y, z], {2: y.sqrt()}
    yield (
        155,
        "double",
        [n, x, y, 0.75, 0.125],
        {1: 0.75 * y + 0.125 * x, 2: 0.75 * y + 0.125 * x},
    )
    # The original CUDA update kernels explicitly use float locals.
    acc = y + x.float().square().double()
    yield (
        72,
        "double",
        [n, x, y, 0.001, 0.125],
        {1: 0.125 * x.float().double() / (acc.float().sqrt().double() + 0.001), 2: acc},
    )
    prev = 0.75 * y.float().double()
    velocity = prev + 0.125 * x
    yield (
        85,
        "double",
        [n, x, y, 0.75, 0.125],
        {1: 1.75 * velocity.float().double() - prev, 2: velocity},
    )
    gi = x.float().double()
    h = 0.75 * y + 0.25 * gi * gi
    yield (
        185,
        "double",
        [n, x, y, 0.75, 0.001, 0.125],
        {1: 0.125 * x / (h.float().sqrt().double() + 0.001), 2: h},
    )
    scores = torch.randn(n, 4, dtype=x.dtype).softmax(1)
    labels = (i % 4).double()
    ref = scores.float()
    ref[torch.arange(n), labels.long()] -= 1.0
    yield (
        104,
        "double",
        [torch.zeros_like(scores), x, scores, labels, n, 4, 1, -1],
        {0: (ref * x.float()[:, None]).double()},
    )
    values = torch.randn(n, 2, 3, dtype=x.dtype)
    folded = values[:, 0] + values[:, 1].roll(1, 0)
    yield (
        127,
        "double",
        [torch.zeros_like(folded), values, n * 6, 6, n, 3, 1, 1],
        {0: folded},
    )

    # Sparse updates use an atomic bias and plain values in the same array.
    keys = torch.tensor([1, 0, 2])
    sizes = torch.tensor([3])
    values = torch.randn(3, dtype=x.dtype)
    for extra in (0, 4):
        weights = torch.randn(3, n + extra, dtype=x.dtype)
        grads = torch.randn(3, n * (2 if extra else 1), dtype=x.dtype)
        scale = weights[:, 2:3] if extra else 1.0
        wd = 0.03125 if n % 2 else 0.0
        for op in (30, 45):
            target = weights.clone()
            original = weights[:, extra:]
            if op == 30:
                args = [
                    weights,
                    grads,
                    keys,
                    sizes,
                    n,
                    grads.size(1),
                    weights.size(1),
                    0,
                    0.125,
                    wd,
                    extra,
                    0,
                ]
                g = 0.125 * grads[keys.argsort(), :n]
                delta = 0.125 * grads[keys.argsort(), -n:] * scale
            else:
                args = [
                    weights,
                    weights.size(1),
                    x,
                    n,
                    values,
                    sizes,
                    keys,
                    0,
                    0.125,
                    wd,
                    extra,
                    0,
                ]
                g = 0.125 * x
                delta = g * values[keys.argsort(), None] * scale
            target[:, extra:] = original * (1 - wd * scale) - delta
            if extra:
                target[:, 3] -= (g * original * scale).sum(1)
            yield op, "double", args, {0: target}
    # Endpoints, exact halfway samples and an out-of-image box.
    image = torch.randn(1, 1, 3, 3, dtype=x.dtype)
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [-1.0, -1.0, -0.25, -0.25]])
    interpolated = torch.nn.functional.interpolate(
        image.float(), size=(5, 5), mode="bilinear", align_corners=True
    )
    out = torch.cat((interpolated, torch.full_like(interpolated, -5.0)))
    yield (
        128,
        "double",
        [50, image, boxes, 2, 1, 3, 3, 5, 5, 1, -5.0, torch.zeros_like(out)],
        {11: out},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=343000)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--seconds", type=float)
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    rows = cases()
    start = time.monotonic()
    passed = Counter()
    failures = Counter()
    worst = Counter()
    cache = {}
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for j in range(a.count):
            torch.manual_seed(a.seed + j)
            n = (15, 32, 63, 128, 257, 511, 1025)[j % 7]
            for i, ty, inputs, answers in samples(n):
                r = rows[i]
                name = r["name"] + "<" + ",".join([ty] * len(r["types"])) + ">"
                try:
                    if name not in cache:
                        cache[name] = cp.RawModule(
                            code=source(r), name_expressions=[name]
                        ).get_function(name)

                    def wrap(x):
                        if not torch.is_tensor(x):
                            return x
                        if x.dtype == torch.float64:
                            x = x.view(torch.int64)
                        return x.to("mps")

                    data = list(map(wrap, inputs))
                    args = tuple(
                        cp.asarray(x) if torch.is_tensor(x) else x for x in data
                    )
                    old = state.counts["compiler/llvm_metal"]
                    length = n * (6 if i == 127 else 4 if i == 104 else 1)
                    cache[name](((length + 127) // 128,), (128,), args)
                    assert state.counts["compiler/llvm_metal"] == old + 1
                    for slot, t in enumerate(data):
                        if not torch.is_tensor(t):
                            continue
                        ref = answers.get(slot, inputs[slot])
                        v = t.cpu().view(ref.dtype)
                        if (
                            slot not in answers
                            or ty == "int"
                            or i in (66, 85, 104, 127, 168)
                        ):
                            assert torch.equal(v, ref), slot
                        else:
                            tol = (
                                5e-7
                                if i in (72, 185, 128)
                                else 3e-13
                                if i in (30, 45)
                                else 2e-14
                            )
                            torch.testing.assert_close(v, ref, atol=tol, rtol=tol)
                        if slot in answers:
                            worst[name] = max(worst[name], float((v - ref).abs().max()))
                    passed[name] += 1
                except Exception as exc:
                    if not failures[name]:
                        print(i, name, type(exc).__name__, str(exc)[:180], flush=True)
                    failures[name] += 1
            elapsed = time.monotonic() - start
            if j % 100 == 0:
                print(
                    j + 1,
                    round(elapsed, 2),
                    passed.total(),
                    failures.total(),
                    flush=True,
                )
            if failures or a.seconds and elapsed >= a.seconds:
                break
    assert info == runtime_info(torch)
    result = dict(
        software=info,
        manifest=LOCK,
        implicit_fallback=False,
        seed=a.seed,
        batches=j + 1,
        elapsed=elapsed,
        passed=passed,
        failed=failures,
        max_abs=worst,
    )
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(j + 1, passed.total(), failures.total())
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
