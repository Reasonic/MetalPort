"""Exercise the previously rejected SM89 direct-call images on Metal."""

import argparse
import json
import os
from pathlib import Path

import torch
import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from benchmarks.compatibility.fetch import digest
from .binary import SM89_FOLLOWUP, FORMATS, PANELS, cases, prepare, numerical, snapshot
from .sm89_paths import reach
from .sm89_replay import PAIRS, SEED, run_panel
from .verify_sm89_calls import REPORTS as BASE
from .verify_sm89_gaps import entries

FIELD_SEED = 984173


def selected(version):
    manifest = json.loads((BASE / f"sm89_replay-{version}.json").read_bytes())
    return {
        (p, i): n
        for p, i, status, b, n in manifest["inventory"]
        if b and status == "translation"
    }


def exercise(root, version, state, additional):
    baseline = entries(json.loads((BASE / f"binary-{version}.json").read_bytes()))
    pending = selected(version)
    if additional:
        pending = {
            (p, i): 0
            for p in PANELS
            for i in sorted(SM89_FOLLOWUP[p])
            if (p, i) not in pending
        }
    tests = {p: cases(p, FIELD_SEED) for p in PANELS}
    probes = []
    for (p, i), count in pending.items():
        for suffix in FORMATS[3:]:
            path = root / p / f"{i}.{suffix}"
            assert digest(path.read_bytes()) == baseline[p, i]["sha256"][suffix]
        if not count:
            continue
        path = root / p / f"{i}.cubin"
        batch = tests[p][i].copy()
        if (p, i) == ("primary", 194):
            # Both index bounds must take the slow path. Keep valid
            # columns in the same launch and compare every output.
            args, refs, grid, block = snapshot(batch[0])
            args[2][0] = -1
            args[2][-1] = args[1].shape[1]
            refs[0][:, [0, -1]] = float("inf")
            batch.append((args, refs, grid, block))
            for suffix in FORMATS[3:]:
                op = prepare(root / p / f"{i}.{suffix}", "sass", state)
                # check_launch asserts on mismatches before reducing the
                # error. The scalar maximum includes inf - inf here.
                numerical.check_launch(op.compiled, op, *batch[-1])
        sites = [reach(path, k, state, batch) for k in range(count)]
        print(p, i, count, sum(any(r["taken"]) for r in sites), flush=True)
        probes.append(dict(panel=p, id=i, sites=sites))
    results = []
    for p in PANELS:
        ids = [i for q, i in pending if q == p]
        results.extend(run_panel(root, p, ids, state))
    return probes, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    parser.add_argument(
        "--additional",
        action="store_true",
        help="Replay the four additional passes without device functions",
    )
    args = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    software = runtime_info(torch)
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        probes, results = exercise(args.root, software["torch"], state, args.additional)
    assert software == runtime_info(torch)
    report = dict(
        software=software,
        implicit_fallback=False,
        seed=SEED,
        pairs=PAIRS,
        field_seed=FIELD_SEED,
        probes=probes,
        results=results,
    )
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("launches", sum(r["launches"] for r in results))


if __name__ == "__main__":
    main()
