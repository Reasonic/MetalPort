"""Exercise nested, unrolled and sparse SM89 loops outside the fixed inputs."""

import argparse
import json
import os
from pathlib import Path

import torch
import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from benchmarks.compatibility.fetch import digest
from .binary import launch, prepare
from .oracles import dims, rect

LENGTHS = (
    1,
    2,
    3,
    4,
    5,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    95,
    96,
    97,
    127,
    128,
    129,
    257,
    321,
)


def stress(j, n):
    # Deliberately undersubscribe the grid. Force repeated visits to
    # both loop headers and transitions between remainder and main loops.
    h, w = 11 + j, n + 9
    x = torch.randn(h, w)
    grid, block = (1, 1), (3 + j % 4, 2)
    yield (
        "primary",
        173,
        ([h, w, x, w, torch.zeros_like(x), w], {4: x.square()}, grid, block),
    )
    padded = x[torch.arange(-1, h + 1).clamp(0, h - 1)]
    yield (
        "reserve",
        136,
        (
            [-1, h + 1, w, x, w, 0, h - 1, torch.zeros_like(padded), w],
            {7: padded},
            grid,
            block,
        ),
    )
    z = torch.zeros(7 * n + 3)
    yield (
        "primary",
        52,
        ([z, z.numel(), 3.25], {0: torch.full_like(z, 3.25)}, (1,), (7,)),
    )
    # Different trip counts within one threadgroup, including empty ranges.
    a = torch.randn(5, 13)
    b = torch.randn(17, 13)
    starts = torch.arange(5, dtype=torch.int32)
    counts = torch.tensor([0, 1, 3, 4, 5 + j % 8], dtype=torch.int32)
    spans = torch.stack((starts, starts + counts), dim=1)
    total = a.clone()
    for row, (first, last) in enumerate(spans.tolist()):
        for k in range(first, last):
            total[row] += b[k]
    yield (
        "reserve",
        126,
        ([a, dims(5, 13, 13), b, dims(17, 13, 13), spans], {0: total}, *rect(5, 13)),
    )
    # Square CSR, unique columns per row. Two populated rows have
    # different lengths. Remaining rows exercise the early EXIT.
    size = n + 3
    count = max(1, n // 2)
    offsets = torch.full((size + 1,), n + count, dtype=torch.int32)
    offsets[0], offsets[1] = 0, n
    cols = torch.cat((torch.randperm(size)[:n], torch.randperm(size)[:count]))
    rows = torch.cat(
        (torch.zeros(n, dtype=torch.long), torch.ones(count, dtype=torch.long))
    )
    values = torch.randn(n + count)
    dense = torch.randn(size, size)
    sm = torch.zeros_like(dense)
    sm[rows, cols] = values
    csr = [offsets, cols.int(), values]
    dim = dims(size, size, size)
    warp = (((size + 3) // 4,), (32, 4))
    for i, ref in ((49, dense[cols, rows]), (79, dense[rows, cols])):
        yield (
            "reserve",
            i,
            ([dense, dim, *csr, torch.zeros_like(values)], {5: ref * values}, *warp),
        )
    for i, ref in ((54, sm), (84, sm.T)):
        yield "reserve", i, ([torch.zeros_like(dense), dim, *csr], {0: ref}, *warp)
    for i, ref in ((183, sm.T), (198, sm)):
        yield "reserve", i, ([dense, dim, 0.5, *csr], {0: dense + 0.5 * ref}, *warp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--seed", type=int, default=812143)
    p.add_argument("--root", type=Path, default=Path(".cache/binary"))
    a = p.parse_args()
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    torch.set_num_threads(1)
    report = dict(
        software=runtime_info(torch),
        implicit_fallback=False,
        seed=a.seed,
        sha256={},
        rounds=[],
    )
    kernels = {}
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for j, n in enumerate(LENGTHS):
            torch.manual_seed(a.seed + j)
            for panel, i, args in stress(j, n):
                results = {}
                for suffix in ("cubin", "native.fatbin"):
                    path = Path(panel) / f"{i}.{suffix}"
                    if path not in kernels:
                        report["sha256"][str(path)] = digest(
                            (a.root / path).read_bytes()
                        )
                        kernels[path] = prepare(a.root / path, "sass", state)
                    results[suffix] = launch(kernels[path], state, panel, i, [args])
                assert results["cubin"] == results["native.fatbin"]
                report["rounds"].append(
                    dict(panel=panel, id=i, length=n, results=results)
                )
            print(n, len(report["rounds"]), flush=True)
    assert runtime_info(torch) == report["software"] and len(report["rounds"]) == 200
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    a.dest.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
