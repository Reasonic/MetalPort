"""Repeat fixed inputs on both native layouts when launch errors differ."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch
import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from .architectures import fingerprint, inventory
from .binary import FORMATS, cases, prepare
from .numerical import check_launch


def variations(report):
    bare = {
        (r["panel"], r["id"]): r["max_abs"]
        for r in report["results"]
        if r["layout"] == "cubin"
    }
    return {
        (r["panel"], r["id"]): (bare[r["panel"], r["id"]], r["max_abs"])
        for r in report["results"]
        if r["layout"] == "native.fatbin" and r["max_abs"] != bare[r["panel"], r["id"]]
    }


def measure(path, root, repeat):
    raw = path.read_bytes()
    report = json.loads(raw)
    arch = report["arch"]
    assert report["software"] == runtime_info(torch)
    changes = variations(report)
    assert changes, "No differences in per-layout error maxima"
    rows = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for (panel, i), errors in changes.items():
            assert inventory(root, arch, panel) == report["inputs"][panel]
            asm = (root / "ptx" / panel / f"{i}.ptx").read_bytes()
            assert b"atom.global.add.f32" in asm
            kernels = {
                suffix: prepare(root / "bin" / panel / f"{i}.{suffix}", "sass", state)
                for suffix in FORMATS[3:]
            }
            for j in range(report["pairs"]):
                seed = report["seed"] + 2 * j
                tests = cases(panel, seed)[i]
                for index, test in enumerate(tests):
                    hist = {key: Counter() for key in kernels}
                    start = state.counts["compiler/llvm_metal"]
                    for k in range(repeat):
                        # Alternate the leading layout on every repetition.
                        for layout in list(kernels)[:: 1 if k % 2 else -1]:
                            op = kernels[layout]
                            hist[layout][check_launch(op.compiled, op, *test)] += 1
                    assert state.counts["compiler/llvm_metal"] - start == repeat * 2
                    rows.append(
                        dict(
                            panel=panel,
                            id=i,
                            seed=seed,
                            trial=index,
                            hist={k: sorted(v.items()) for k, v in hist.items()},
                        )
                    )
                print(arch, panel, i, j + 1, flush=True)
    return dict(
        replay=fingerprint(raw), repeat=repeat, software=runtime_info(torch), rows=rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=int, default=128)
    args = parser.parse_args()
    if (
        not __debug__
        or args.repeat < 2
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error(
            "Requires MPS, assertions, at least two repetitions and disabled implicit fallback"
        )
    torch.set_num_threads(1)
    result = measure(args.replay, args.root, args.repeat)
    args.output.write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
