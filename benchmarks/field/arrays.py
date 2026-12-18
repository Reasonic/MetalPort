"""Exercise resident CuPy host operations on slices and transposed arrays."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import metalport
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=711000)
    p.add_argument("--count", type=int, default=60)
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    info = runtime_info(torch)
    counts = Counter()
    errors = {}
    fp16_disagreements = Counter()
    with torch.inference_mode(), use_compiler(), metalport.enable("mps"):
        for j in range(a.count):
            gen = np.random.default_rng(a.seed + j)
            m, n = map(int, gen.integers(1, 18, 2))
            kind = (
                np.float32,
                np.int32,
                np.uint8,
                np.float16,
                np.int64,
                np.int8,
                np.bool_,
            )[j % 7]
            shape = (n + 2, m * 2 + 2)
            x = gen.integers(0, 101, shape).astype(kind)
            if kind == np.int64:
                x = (x - 50) * 2**33
            if kind == np.bool_:
                x = gen.integers(0, 2, shape).astype(kind)
            if x.dtype.kind == "f":
                x = gen.normal(size=x.shape).astype(kind)
            d = cp.asarray(x)
            cpu = x[1:-1, 1:-1:2].T
            gpu = d[1:-1, 1:-1:2].T
            pred = cpu > 0
            test = cp.asarray(pred)

            def check(name, func, fp=False):
                key = kind.__name__ + "/" + name
                try:
                    want = func(np, cpu, pred)
                    if kind == np.float16 and name in ("sum", "mean"):
                        # NumPy can sum strided inputs in half precision.
                        # Compare against one FP16 rounding of the FP64 result.
                        precise = func(np, cpu.astype("d"), pred).astype("e")
                        if not np.allclose(want, precise, rtol=0.002, atol=0.002):
                            fp16_disagreements[name] += 1
                        want = precise
                    got = func(cp, gpu, test)
                    assert got.device.type == "mps"
                    out = got.get()
                    assert out.shape == want.shape and out.dtype == want.dtype, (
                        out.dtype,
                        want.dtype,
                    )
                    if fp:
                        tol = 0.002 if kind == np.float16 else 3e-5
                        np.testing.assert_allclose(out, want, atol=tol, rtol=tol)
                    else:
                        np.testing.assert_array_equal(out, want)
                    counts[key] += 1
                except Exception as exc:
                    if key not in errors:
                        errors[key] = dict(
                            seed=a.seed + j,
                            message=f"{type(exc).__name__} {str(exc)[:240]}",
                        )
                        print(key, errors[key], flush=True)

            pads = tuple(tuple(map(int, v)) for v in gen.integers(0, 6, (2, 2)))
            for mode in ("constant", "reflect", "symmetric", "edge", "wrap"):
                check("pad-" + mode, lambda p, x, _: p.pad(x, pads, mode=mode))
            check("transpose", lambda p, x, _: p.transpose(x, (1, 0)))
            check("where", lambda p, x, t: p.where(t, x, p.zeros_like(x)))
            check("expand_dims", lambda p, x, _: p.expand_dims(x, (-1, 0)))
            check("cast", lambda p, x, _: x.astype(p.float32))
            check("ones", lambda p, x, _: p.ones_like(x))
            check("full", lambda p, x, _: p.full(x.shape, 1, dtype=x.dtype))
            check("full_like", lambda p, x, _: p.full_like(x, 1))
            check("sum", lambda p, x, _: x.sum(axis=1, keepdims=True), True)
            check("max", lambda p, x, _: p.max(x, axis=-1))
            check("min", lambda p, x, _: x.min(axis=0))
            if kind != np.bool_:
                check("clip", lambda p, x, _: p.clip(x, 0, 70))
                check("abs", lambda p, x, _: p.abs(x))
            if x.dtype.kind == "f":
                check("mean", lambda p, x, _: p.mean(x, axis=(0, 1)), True)
                check("sqrt", lambda p, x, _: p.sqrt(p.abs(x)), True)
                check("exp", lambda p, x, _: p.exp(-x), True)
                check("ceil", lambda p, x, _: p.ceil(x))
                check(
                    "scale", lambda p, x, _: (1.25 - x) * 0.5 / (1.0 + p.abs(x)), True
                )
                check("reciprocal", lambda p, x, _: 2.0 / (1.0 + p.abs(x)), True)
            np.testing.assert_array_equal(d.get(), x)
            if j % 500 == 0:
                print(j, counts.total(), len(errors), flush=True)
    assert runtime_info(torch) == info
    a.output.write_text(
        json.dumps(
            dict(
                software=info,
                implicit_fallback=False,
                seed=a.seed,
                count=a.count,
                totals=counts,
                failures=errors,
                fp16_numpy_differences=fp16_disagreements,
            ),
            indent=2,
        )
        + "\n"
    )
    print(counts.total(), len(errors))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
