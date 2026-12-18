"""Exhaust unit extents of the reserve panel's two-output scatter on CuPy."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch

import metalport
from benchmarks.field.corpus import RESERVE, cases, source
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from metalport.runtime import Unsupported


def shapes():
    # Strict superset of the stress generator along each unit-extent plane.
    for b in range(1, 26):
        for x in range(1, 72):
            for y in range(1, 54):
                if 1 in (b, x, y):
                    yield b, x, y


def exercise(op, b, x, y, mode, trim):
    def guarded(width):
        arr = torch.randint(-32, 32, (b * width + 8,)).float()
        return arr, arr.to("mps")

    a, left = guarded(x)
    c, right = guarded(y)
    t, inp = guarded(x + y)
    left_view = left[3:-5]
    right_view = right[3:-5]
    if trim:
        assert mode == "both" and right_view.numel() > 1
        right_view = right_view[:-1]
    args = (
        x,
        cp.asarray(left_view) if mode != "right" else None,
        y,
        cp.asarray(right_view) if mode != "left" else None,
        b,
        cp.asarray(inp[3:-5]),
    )
    try:
        op(((b * (x + y) + 31) // 32,), (32,), args)
    except Unsupported as exc:
        if not trim or "out of bounds" not in str(exc):
            raise
    else:
        assert not trim
        data = t[3:-5].view(b, x + y)
        if mode != "right":
            a[3:-5].view(b, x).add_(data[:, :x])
        if mode != "left":
            c[3:-5].view(b, y).add_(data[:, x:])
    assert (
        torch.equal(a, left.cpu())
        and torch.equal(c, right.cpu())
        and torch.equal(t, inp.cpu())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=4080000)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    row = cases(True)[66]
    assert row["name"] == "deinter_kernel"
    passed, failed = Counter(), Counter()
    details = []
    start = time.monotonic()
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        op = cp.RawModule(
            code=source(row), name_expressions=(row["name"],)
        ).get_function(row["name"])
        for j, (b, x, y) in enumerate(shapes()):
            if a.limit and j >= a.limit:
                break
            torch.manual_seed(a.seed + j)
            for mode in ("both", "left", "right", "guard"):
                negative = mode == "guard"
                if negative and b * y == 1:
                    continue
                before = state.counts["compiler/llvm_metal"]
                try:
                    exercise(op, b, x, y, "both" if negative else mode, negative)
                    if not negative:
                        assert state.counts["compiler/llvm_metal"] == before + 1
                    passed[mode] += 1
                except Exception as exc:
                    why = str(exc)[:180]
                    if not failed[why]:
                        print(b, x, y, mode, why, flush=True)
                    failed[why] += 1
                    details.append([b, x, y, mode])
            if j % 250 == 0:
                print(
                    j + 1,
                    round(time.monotonic() - start, 2),
                    passed.total(),
                    failed.total(),
                    flush=True,
                )
    assert info == runtime_info(torch)
    d = dict(
        software=info,
        implicit_fallback=False,
        seed=a.seed,
        limit=a.limit,
        manifest=RESERVE,
        entry=66,
        passed=passed,
        failed=failed,
        details=details,
    )
    a.output.write_text(json.dumps(d, indent=2) + "\n")
    print(passed, failed)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
