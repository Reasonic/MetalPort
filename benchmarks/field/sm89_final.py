"""Replay both SM89 layouts across the entire fixed field and its last six gaps."""

import argparse
import json
import os
from pathlib import Path

import torch

import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from benchmarks.compatibility.fetch import digest
from .binary import FORMATS, PANELS, SM89_FINAL, cases
from .sm89_helpers import FIELD_SEED
from .sm89_paths import reach
from .sm89_replay import inventory, run_panel
from .verify_sm89_gaps import entries
from .verify_sm89_storage import REPORTS as BASE

SEED = 982041
PAIRS = 512
ALL_SEED = 977254
ALL_PAIRS = 16


def manifest(root, old, state):
    """Verify the image identities and probe the newly reachable call sites."""
    tests = {panel: cases(panel, FIELD_SEED) for panel in PANELS}
    probes = []
    rows = []
    for (p, i), status, bodies, calls in inventory(root, old, old):
        fresh = i in SM89_FINAL[p]
        assert status == ("translation" if fresh else "pass")
        for suffix in FORMATS[3:]:
            raw = (root / p / f"{i}.{suffix}").read_bytes()
            assert digest(raw) == old[p, i]["sha256"][suffix]
        if fresh and bodies:
            path = root / p / f"{i}.cubin"
            sites = [reach(path, j, state, tests[p][i]) for j in range(calls)]
            probes.append(dict(panel=p, id=i, sites=sites))
        rows.append([p, i, bodies, calls])
    assert len(rows) == 400
    return rows, probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = parser.parse_args()
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    torch.set_num_threads(1)
    software = runtime_info(torch)
    old = entries(json.loads((BASE / f"binary-{software['torch']}.json").read_bytes()))
    report = dict(software=software, implicit_fallback=False, field_seed=FIELD_SEED)
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        report["inventory"], report["probes"] = manifest(args.root, old, state)
        print("Probed", report["probes"], flush=True)
        for name, seed, pairs in (("all", ALL_SEED, ALL_PAIRS), ("gains", SEED, PAIRS)):
            results = []
            for panel in PANELS:
                ids = (
                    SM89_FINAL[panel]
                    if name == "gains"
                    else {i for p, i in old if p == panel}
                )
                results += run_panel(
                    args.root,
                    panel,
                    sorted(ids),
                    state,
                    pairs=pairs,
                    seed=seed,
                    guard_seed=FIELD_SEED,
                )
            report[name] = dict(seed=seed, pairs=pairs, results=results)
            print(name, "launches", sum(r["launches"] for r in results), flush=True)
    assert software == runtime_info(torch)
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
