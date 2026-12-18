"""Measure repeated launches from a large working set of production functions."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

import metalport
from benchmarks.field import numerical
from benchmarks.field.stress import shapes
from metalport.benchmark import runtime_info
from metalport.compiler import launch, use_compiler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--passes", type=int, default=4)
    p.add_argument("--seed", type=int, default=1846000)
    p.add_argument("--size", type=int, default=400)
    p.add_argument(
        "--source-only",
        action="store_true",
        help="Bypass only the live owner cache for a same-wheel control",
    )
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    assert a.passes > 0 and 0 < a.size <= 400
    torch.set_num_threads(1)
    info = runtime_info(torch)
    rows = []
    scope = (
        patch.object(launch, "pipeline", lambda kernel, source: launch.shader(source))
        if a.source_only
        else nullcontext()
    )
    with (
        scope,
        torch.inference_mode(),
        use_compiler(),
        metalport.enable("mps") as state,
    ):
        for j in range(a.passes + 1):
            torch.manual_seed(a.seed)
            hits = state.counts["compiler/llvm_metal"]
            compiles = launch.shader.cache_info().misses
            seen = set()
            start = perf_counter()
            for fun, shape in shapes(a.seed, True):
                reserve = fun.__module__.endswith((".held", ".reserve_checks"))
                for i, inputs, outputs, grid, block, *extra in fun(shape):
                    if (reserve, i) in seen:
                        continue
                    seen.add((reserve, i))
                    numerical.execute(
                        i,
                        inputs,
                        outputs,
                        grid,
                        block,
                        *extra,
                        reserve=reserve,
                        cupy=True,
                    )
                    if len(seen) >= a.size:
                        break
                if len(seen) >= a.size:
                    break
            torch.mps.synchronize()
            elapsed = perf_counter() - start
            assert len(seen) == a.size == state.counts["compiler/llvm_metal"] - hits
            row = dict(
                iteration=j,
                seconds=elapsed,
                shader_misses=launch.shader.cache_info().misses - compiles,
                driver_bytes=torch.mps.driver_allocated_memory(),
            )
            print(row, flush=True)
            rows.append(row)
    assert info == runtime_info(torch)
    a.output.write_text(
        json.dumps(
            dict(
                software=info,
                source_only=a.source_only,
                seed=a.seed,
                panel_size=a.size,
                rows=rows,
                implicit_fallback=False,
                median_warm_seconds=median(r["seconds"] for r in rows[1:]),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
