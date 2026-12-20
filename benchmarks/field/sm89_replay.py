"""Replay every newly accepted image and all previously bypassed helpers."""

import argparse
import json
import os
from pathlib import Path
import struct

import torch
import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import sass, use_compiler
from metalport.runtime import Unsupported
from benchmarks.compatibility.fetch import digest
from .binary import FORMATS, PANELS, cases, launch, prepare
from .verify_sm89_gaps import entries
from .verify_sm89_loops import REPORTS as BASE

SEED = 782450
PAIRS = 20


def inventory(root, old, new):
    """Classify the same binaries by the loader, then by the call graph."""
    assert old.keys() == new.keys()
    for key in sorted(old):
        panel, i = key
        assert old[key]["sha256"] == new[key]["sha256"]
        raw = (root / panel / f"{i}.cubin").read_bytes()
        assert digest(raw) == new[key]["sha256"]["cubin"]
        try:
            _, _, code, _, _, bodies = sass._module(raw)
        except Unsupported:
            yield key, "loader", 0, 0
            continue
        calls = sum(
            a & 4095 == 0x944 and (pc + 1) * 16 + (a >> 32) in bodies
            for pc, (a, b) in enumerate(struct.iter_unpack("<QQ", code))
        )
        passed = "rejected" not in new[key]["results"]["cubin"]
        if passed and bodies:
            assert calls >= len(bodies)
        yield key, "pass" if passed else "translation", len(bodies), calls


def run_panel(root, panel, ids, state):
    result = []
    for suffix in FORMATS[3:]:
        kernels = {}
        for i in ids:
            path = root / panel / f"{i}.{suffix}"
            kernels[i] = prepare(path, "sass", state)
        totals = {i: dict(launches=0, guards=0, max_abs=0) for i in kernels}
        for j in range(PAIRS):
            tests = cases(panel, SEED + 2 * j)
            for i, op in kernels.items():
                row = launch(op, state, panel, i, tests[i])
                for metric in ("launches", "guards"):
                    totals[i][metric] += row[metric]
                totals[i]["max_abs"] = max(row["max_abs"], totals[i]["max_abs"])
            print(panel, suffix, j + 1, flush=True)
        result.extend(
            dict(panel=panel, id=i, layout=suffix, **row) for i, row in totals.items()
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = parser.parse_args()
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    torch.set_num_threads(1)
    current = json.loads(args.binary.read_bytes())
    software = runtime_info(torch)
    assert current["software"] == software
    previous = json.loads((BASE / f"binary-{software['torch']}.json").read_bytes())
    old, new = entries(previous), entries(current)
    manifest = []
    selected = {p: [] for p in PANELS}
    for (panel, i), status, bodies, calls in inventory(args.root, old, new):
        prior = old[panel, i]["results"]["cubin"]
        now = new[panel, i]
        assert (status == "pass") == ("rejected" not in now["results"]["cubin"])
        manifest.append([panel, i, status, bodies, calls])
        if status == "pass" and (bodies or "rejected" in prior):
            for suffix in FORMATS[3:]:
                assert (
                    digest((args.root / panel / f"{i}.{suffix}").read_bytes())
                    == now["sha256"][suffix]
                )
            selected[panel].append(i)
    results = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for panel, ids in selected.items():
            results += run_panel(args.root, panel, ids, state)
    assert software == runtime_info(torch)
    report = dict(
        software=software,
        implicit_fallback=False,
        seed=SEED,
        pairs=PAIRS,
        inventory=manifest,
        results=results,
    )
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("replays", len(results), "launches", sum(r["launches"] for r in results))


if __name__ == "__main__":
    main()
