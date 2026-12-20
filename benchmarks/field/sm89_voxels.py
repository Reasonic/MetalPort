"""Force both vector and scalar copy loops in the SM89 voxel feature kernel."""

import argparse
import json
import os
from pathlib import Path

import torch

import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from benchmarks.compatibility.fetch import digest
from .binary import FORMATS, launch, prepare

LENGTHS = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65)


def inputs(width, capacity):
    # A single live cell per batch makes the order of atomic reservations
    # deterministic. Include an empty batch and a count exceeding capacity.
    batches, height, columns = 3, 3, 5
    cells = height * columns
    size = batches * cells
    mask = torch.zeros(size, dtype=torch.int32)
    mask[7] = capacity
    mask[-1] = capacity + 3
    raw = torch.arange(size * capacity * width, dtype=torch.float32) + 1
    points = raw.reshape(size, capacity, width)
    counters = torch.zeros(batches, dtype=torch.int32)
    values = torch.full_like(points, -1)
    counts = torch.zeros_like(mask)
    coords = torch.full((size, 4), -1, dtype=torch.int32)
    args = [
        batches,
        mask,
        points,
        height,
        columns,
        counters,
        cells,
        capacity,
        width,
        values,
        counts,
        coords,
    ]
    reference = {i: args[i].clone() for i in (5, 9, 10, 11)}
    for cell in (7, size - 1):
        batch, local = divmod(cell, cells)
        row, col = divmod(local, columns)
        out = batch * cells
        reference[5][batch] = 1
        reference[9][out].copy_(points[cell])
        reference[10][out] = capacity
        reference[11][out] = torch.tensor([0, 0, row, col])
    return args, reference, (3,), (16,)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    software = runtime_info(torch)
    results = {}
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for layout in FORMATS[3:]:
            path = args.root / "primary" / f"172.{layout}"
            op = prepare(path, "sass", state)
            rows = []
            for width in (4, 5):
                for size in LENGTHS:
                    row = launch(op, state, "primary", 172, [inputs(width, size)])
                    assert row == dict(launches=1, guards=4, max_abs=0)
                    rows.append(dict(width=width, capacity=size, **row))
            results[layout] = dict(sha256=digest(path.read_bytes()), rows=rows)
            print(layout, len(rows))
    assert software == runtime_info(torch)
    report = dict(software=software, implicit_fallback=False, results=results)
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
