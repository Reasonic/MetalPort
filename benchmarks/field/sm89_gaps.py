"""Revisit 273 rejected machine-code programs in 200 rounds, largest group first."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch

import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import sass, use_compiler
from metalport.runtime import Unsupported
from metalport import cupy_ops as cp
from benchmarks.compatibility.fetch import digest
from .binary import PANELS, cases, launch, prepare
from .compact_binary import exits

BASE = Path(__file__).resolve().parents[2] / "evidence/field/compact/sm89-2.9.1.json"
FIRST = "Unsupported code or symbol table"
# Exercise failure after valid lanes have launched, including optimizers that
# already performed writes before encountering the failing arithmetic.
FAULTS = (
    ("primary", 115, 2, 0.0),
    ("primary", 72, 2, -10.0),
    ("primary", 168, 1, -3.0),
    ("reserve", 194, 0, 0.0),
    ("reserve", 143, 3, -20.0),
)


def plan():
    original = json.loads(BASE.read_bytes())
    first, others = [], []
    for batch in original["rounds"]:
        for row in batch["rows"]:
            reason = row["results"]["cubin"].get("rejected")
            if reason:
                (first if reason == FIRST else others).append(row)
    assert (len(first), len(others)) == (117, 156)
    # Keep nearby failures together. The first 117 have a dedicated round
    # each. Pair the next 146 by rejection and keep ten singles.
    others.sort(key=lambda r: r["results"]["cubin"]["rejected"])
    return (
        [[r] for r in first]
        + [others[i : i + 2] for i in range(0, 146, 2)]
        + [[r] for r in others[146:]]
    )


def retry(root, old, tests, state):
    panel, i = old["panel"], old["id"]
    result = dict(
        panel=panel,
        id=i,
        entry=old["entry"],
        before=old["results"]["cubin"]["rejected"],
    )
    path = root / panel / f"{i}.cubin"
    data = path.read_bytes()
    assert digest(data) == old["sha256"]["cubin"]
    try:
        _, _, code, _, _, helpers = sass._module(data)
    except Unsupported as exc:
        result.update(stage="loader", reason=str(exc))
    else:
        result.update(entry_bytes=len(code), helpers=len(helpers))
        try:
            sass.translate(data)
        except Unsupported as exc:
            result.update(stage="translation", reason=str(exc))
        else:
            result["stage"] = "metal"
    routes = []
    for kind in ("cubin", "native.fatbin"):
        file = path.with_suffix("." + kind)
        assert digest(file.read_bytes()) == old["sha256"][kind]
        try:
            op = prepare(file, "sass", state)
        except Unsupported as exc:
            routes.append({"reason": str(exc).splitlines()[0][:120]})
        else:
            routes.append(launch(op, state, panel, i, tests[panel][i]))
    assert routes[0] == routes[1]
    if "reason" in routes[0]:
        if result["stage"] == "metal":
            result.update(stage="backend", **routes[0])
        assert result["reason"] == routes[0]["reason"]
        # A separate PTX file is an input/reference control only.
        file = path.with_suffix(".plain.fatbin")
        assert digest(file.read_bytes()) == old["sha256"]["plain.fatbin"]
        op = prepare(file, "fatbin_ptx", state)
        result["ptx_control"] = launch(op, state, panel, i, tests[panel][i])
    else:
        assert result["stage"] == "metal"
        result.update(
            cubin=routes[0], machine_only=routes[1], rejected_offsets=exits(data)
        )
    return result


def failures(root, tests, state):
    rows = []
    for panel, i, slot, value in FAULTS:
        params, _, grid, block, *_ = tests[panel][i][0]
        args = [a.clone() if torch.is_tensor(a) else a for a in params]
        args[slot].flatten()[1] = value
        for layout in ("cubin", "native.fatbin"):
            fn = prepare(root / panel / f"{i}.{layout}", "sass", state)
            buffers = [a.to("mps") if torch.is_tensor(a) else a for a in args]
            try:
                fn(
                    grid,
                    block,
                    tuple(cp.asarray(v) if torch.is_tensor(v) else v for v in buffers),
                )
            except Unsupported as exc:
                assert "device assertion" in str(exc)
            else:
                raise AssertionError((panel, i, "unguarded helper"))
            compared = 0
            for actual, before in zip(buffers, args, strict=True):
                if torch.is_tensor(actual):
                    assert torch.equal(
                        actual.cpu().view(torch.uint8), before.view(torch.uint8)
                    )
                    compared += 1
            rows.append(dict(panel=panel, id=i, layout=layout, unchanged=compared))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=Path(".cache/binary"))
    p.add_argument("--seed", type=int, default=528143)
    a = p.parse_args()
    assert __debug__ and torch.backends.mps.is_available()
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    torch.set_num_threads(1)
    report = dict(
        software=runtime_info(torch),
        implicit_fallback=False,
        seed=a.seed,
        baseline=digest(BASE.read_bytes()),
        rounds=[],
    )
    # Build reference tensors outside the CUDA compatibility context.
    panels = [
        {panel: cases(panel, a.seed + 2 * j) for panel in PANELS} for j in range(4)
    ]
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for n, group in enumerate(plan(), 1):
            tests = panels[(n - 1) % 4]
            rows = [retry(a.root, old, tests, state) for old in group]
            report["rounds"].append(dict(number=n, rows=rows))
            print(
                n,
                *(f"{r['panel']}/{r['id']} {r.get('reason', 'pass')}" for r in rows),
                flush=True,
            )
        report["faults"] = failures(a.root, panels[0], state)
    assert runtime_info(torch) == report["software"]
    print(Counter(r["stage"] for b in report["rounds"] for r in b["rows"]))
    a.dest.write_text(json.dumps(report, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
