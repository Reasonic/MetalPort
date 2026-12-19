"""Force stride-loop backedges with small, irregular threadgroup sizes."""

import argparse
import json
import os
from pathlib import Path

import torch
import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from .binary import STRIDE_CASES, cases, launch, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    parser.add_argument("--seed", type=int, default=8742401)
    parser.add_argument("--repeat", type=int, default=1)
    a = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available() and a.repeat > 0
    torch.set_num_threads(1)
    report = dict(
        software=runtime_info(torch),
        implicit_fallback=False,
        seed=a.seed,
        repeat=a.repeat,
        rows=[],
    )
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for panel, ids in STRIDE_CASES.items():
            ops = {
                i: prepare(a.root / panel / f"{i}.cubin", "sass", state)
                for i in sorted(ids)
            }
            for j in range(a.repeat):
                panel_cases = cases(panel, a.seed + j * 2)
                for i, op in ops.items():
                    changed = []
                    for inputs, outputs, grid, block, *rest in panel_cases[i]:
                        assert all(t == 1 for t in block[1:])
                        # Independent blocks can select rows. Keep their count
                        # unchanged and vary only the threadgroup width.
                        for width in (1, 7, 17, 33):
                            changed.append((inputs, outputs, grid, (width,), *rest))
                    print(panel, j, i, flush=True)
                    result = launch(op, state, panel, i, changed)
                    report["rows"].append(dict(panel=panel, repeat=j, id=i, **result))
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
