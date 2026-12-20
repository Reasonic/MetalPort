"""Observe FP32 atomic-add order across launches of a single CUDA binary."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch
import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from benchmarks.compatibility.fetch import digest
from .binary import FORMATS, cases, prepare
from .numerical import check_launch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path(".cache/binary"))
    p.add_argument("--seed", type=int, default=984173)
    p.add_argument("--repeat", type=int, default=256)
    p.add_argument(
        "--machine", action="store_true", help="Include both SM89 file layouts"
    )
    args = p.parse_args()
    assert (
        __debug__
        and args.repeat > 0
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    rows = []
    hashes = {}
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        tests = cases("primary", args.seed)[150]
        for suffix in FORMATS if args.machine else FORMATS[:3]:
            fixture = args.root / "primary" / f"150.{suffix}"
            hashes[suffix] = digest(fixture.read_bytes())
            op = prepare(
                fixture, "fatbin_ptx" if suffix in FORMATS[:3] else "sass", state
            )
            for index, test in enumerate(tests):
                start = state.counts["compiler/llvm_metal"]
                errors = Counter(
                    check_launch(op.compiled, op, *test) for _ in range(args.repeat)
                )
                assert state.counts["compiler/llvm_metal"] - start == args.repeat
                rows.append(
                    dict(
                        layout=suffix,
                        trial=index,
                        forward=bool(test[0][7]),
                        histogram=sorted(errors.items()),
                    )
                )
    result = dict(
        software=runtime_info(torch),
        implicit_fallback=False,
        seed=args.seed,
        repeat=args.repeat,
        sha256=hashes,
        rows=rows,
    )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        len(rows) * args.repeat,
        "launches",
        sum(len(r["histogram"]) > 1 for r in rows),
        "varying maxima",
    )


if __name__ == "__main__":
    main()
