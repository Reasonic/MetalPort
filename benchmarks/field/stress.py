"""Seeded execution and memory checks across both production CUDA panels."""

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import torch

import metalport
from benchmarks.field import held, numerical, oracles, reserve_checks
from benchmarks.field.corpus import LOCK, RESERVE
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler


def shapes(seed, both=False):
    rng = random.Random(seed)
    yield numerical.probes, (rng.randint(4, 135), rng.randint(1, 83))
    yield (
        numerical.layouts,
        (
            None,
            None,
            rng.randint(1, 4),
            rng.randint(1, 5),
            rng.randint(2, 27),
            rng.choice([32, 64, 96, 128]),
        ),
    )
    yield numerical.voxels, rng.randint(0, 1)
    height = rng.randint(3, 10)
    yield oracles.operators, (height, rng.randint(height, 16))
    yield held.probes, (rng.randint(3, 25), rng.randint(1, 71), rng.randint(2, 53))

    if both:
        yield reserve_checks.probes, (height, rng.randint(height, 16))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--seed", type=int, default=1100000)
    p.add_argument("--count", type=int, default=50)
    p.add_argument(
        "--both",
        action="store_true",
        help="Exercise all 200 entries of the second panel",
    )
    p.add_argument("--cupy", action="store_true")
    p.add_argument("--seconds", type=float)
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    start = time.monotonic()
    counts = Counter()
    errors = Counter()
    bad = Counter()
    a.path.parent.mkdir(exist_ok=True, parents=True)
    with (
        torch.inference_mode(),
        use_compiler(),
        metalport.enable("mps") as state,
        a.path.open("x") as f,
    ):
        for j in range(a.count):
            seed = a.seed + j
            torch.manual_seed(seed)
            for fun, shape in shapes(seed, a.both):
                reserve = fun in (held.probes, reserve_checks.probes)
                for i, inputs, outputs, grid, block, *extra in fun(shape):
                    key = ("reserve" if reserve else "primary") + "/" + str(i)
                    before = state.counts["compiler/llvm_metal"]
                    try:
                        error = numerical.execute(
                            i,
                            inputs,
                            outputs,
                            grid,
                            block,
                            *extra,
                            reserve=reserve,
                            cupy=a.cupy,
                        )
                        assert state.counts["compiler/llvm_metal"] == before + 1
                        errors[key] = max(error, errors[key])
                        counts[key] += 1
                    except Exception as exc:
                        if bad[key] < 5:
                            print(seed, key, shape, str(exc)[:125], flush=True)
                        bad[key] += 1
                        print(
                            json.dumps(
                                dict(
                                    seed=seed,
                                    key=key,
                                    shape=shape,
                                    error=str(exc)[:512],
                                )
                            ),
                            file=f,
                            flush=True,
                        )
            elapsed = time.monotonic() - start
            if j % 100 == 0:
                print(j + 1, round(elapsed, 1), counts.total(), bad.total(), flush=True)
            if (a.seconds and elapsed >= a.seconds) or bad.total() >= 50:
                break
    assert info == runtime_info(torch)
    results = dict(
        software=info,
        both=a.both,
        cupy=a.cupy,
        panels=[LOCK, RESERVE],
        implicit_fallback=False,
        seed=a.seed,
        count=j + 1,
        elapsed_s=elapsed,
        passed=counts,
        failed=bad,
        max_abs=errors,
    )
    a.path.with_suffix(".meta.json").write_text(json.dumps(results, indent=2) + "\n")
    print(j + 1, round(elapsed, 1), counts.total(), bad.total())
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
