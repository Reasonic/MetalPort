"""Stress one field input pair, keeping the prepared kernels and seed fixed."""

import argparse
import json
import os
from pathlib import Path

import torch
import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from .architectures import inventory
from .binary import PANELS, cases, guards, launch, prepare


def run(root, arch, panel, seed, repeat, layout, kernel_id=None):
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available() and repeat > 0
    torch.set_num_threads(1)
    report = dict(
        software=runtime_info(torch),
        arch=arch,
        panel=panel,
        layout=layout,
        seed=seed,
        repeat=repeat,
        implicit_fallback=False,
        inputs=inventory(root, arch, panel),
        results=[],
    )
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        tests = cases(panel, seed)
        witnesses = cases(panel, 984173)
        jobs = []
        for i in sorted(tests) if kernel_id is None else (kernel_id,):
            batch = tests[i]
            op = prepare(root / "bin" / panel / f"{i}.{layout}", "sass", state)
            added = not any(list(guards.cuts(*t[:2])) for t in batch)
            if added:
                witness = next(t for t in witnesses[i] if list(guards.cuts(*t[:2])))
                batch = [*batch, witness]
            report["results"].append(
                dict(id=i, supplemented=added, launches=0, guards=0, max_abs=0)
            )
            jobs.append((i, op, batch, report["results"][-1]))
        for j in range(repeat):
            for i, op, batch, totals in jobs:
                try:
                    row = launch(op, state, panel, i, batch)
                except Exception as exc:
                    exc.add_note(
                        f"SM{arch} {panel}/{i}.{layout} seed={seed} repeat={j}"
                    )
                    raise
                for key in ("guards", "launches"):
                    totals[key] += row[key]
                totals["max_abs"] = max(totals["max_abs"], row["max_abs"])
            if (j + 1) % max(8, repeat // 8) == 0:
                print(arch, panel, seed, j + 1, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--arch", type=int, required=True)
    p.add_argument("--panel", choices=PANELS, default="primary")
    p.add_argument("--id", type=int, dest="kernel_id")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--repeat", type=int, default=128)
    p.add_argument("--layout", choices=("cubin", "native.fatbin"), default="cubin")
    args = p.parse_args()
    data = run(
        args.root,
        args.arch,
        args.panel,
        args.seed,
        args.repeat,
        args.layout,
        args.kernel_id,
    )
    args.output.write_text(json.dumps(data, allow_nan=False) + "\n")
