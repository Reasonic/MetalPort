"""Exercise slow device calls omitted by the ordinary storage panel."""

import argparse
import json
import os
from pathlib import Path

import torch

import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from benchmarks.compatibility.fetch import digest
from .binary import FORMATS, cases, launch, prepare, snapshot
from .sm89_helpers import FIELD_SEED
from .sm89_paths import reach
from .sm89_storage import negatives
from .verify_sm89_gaps import entries
from .verify_sm89_helpers import REPORTS as BASE


def extra_inputs(tests):
    a, _, grid, block = snapshot(tests["primary"][109][0])
    a = list(a)
    # Only the first row is live. Large divisors require full-width division.
    a[0].zero_()
    a[2].zero_()
    a[3].fill_(1)
    a[4] = a[5] = 2**35 + 9
    a[6] = 1
    yield "primary", 109, 2, [(a, {2: a[1].clone()}, grid, block)]

    a, _, grid, block = snapshot(tests["primary"][118][0])
    pool = []
    for x in (2.0**-127, 2.0**126, 0.0, 2.0**127):
        a[4].fill_(x)
        a[4][0, 0] = 2.0
        expected = (a[4] / 2).unsqueeze(-1).expand_as(a[6])
        pool.append(snapshot((a, {6: expected}, grid, block)))
    yield "primary", 118, 1, pool

    a, _, grid, block = snapshot(tests["reserve"][189][0])
    a = list(a)
    bias = []
    for x, threshold, cap, scale in (
        (2.0**-129, 0.5, 2.0, 2.0**-127),
        (2.0**-127, 0.5, 2.0, 1.0),
        (0.5, 2.0**-127, 2.0, 1.0),
        (0.25, 0.5, 2.0**126, 1.0),
        (2.0**-126, 0.5, 2.0**126, 1.0),
        (2.0**-100, 2.0**-101, 2.0, 1.0),
    ):
        a[1].fill_(x)
        a[2:5] = [threshold, cap, scale]
        ratio = a[1] / scale
        expected = torch.where(
            ratio < threshold,
            a[0] / (threshold / ratio).clamp(max=cap),
            a[0] * (ratio / threshold).clamp(max=cap),
        )
        bias.append(snapshot((a, {0: expected}, grid, block)))
    yield "reserve", 189, 4, bias

    a, _, grid, block = snapshot(tests["reserve"][197][0])
    # A zero numerator enters the double division helper.
    a[1].zero_()
    a[1][0, 0] = 1.0
    yield "reserve", 197, 1, [(a, {0: a[1].tanh()}, grid, block)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    software = runtime_info(torch)
    prior = entries(
        json.loads((BASE / f"binary-{software['torch']}.json").read_bytes())
    )
    tests = {panel: cases(panel, FIELD_SEED) for panel in ("primary", "reserve")}
    rows = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for panel, i, count, inputs in extra_inputs(tests):
            for layout in FORMATS[3:]:
                path = args.root / panel / f"{i}.{layout}"
                sha = digest(path.read_bytes())
                assert sha == prior[panel, i]["sha256"][layout]
                original = prepare(path, "sass", state)
                runs = [
                    launch(original, state, panel, i, [sample]) for sample in inputs
                ]
                sites = [reach(path, j, state, inputs) for j in range(count)]
                assert all(any(site["taken"]) for site in sites)
                rows.append(
                    dict(
                        panel=panel,
                        id=i,
                        layout=layout,
                        sha256=sha,
                        runs=runs,
                        sites=sites,
                    )
                )
                print(panel, i, layout, count, max(r["max_abs"] for r in runs))
        rollback = list(
            negatives(args.root, "primary", 100, tests["primary"][100], state)
        )
    assert software == runtime_info(torch)
    data = dict(
        software=software,
        implicit_fallback=False,
        seed=FIELD_SEED,
        rows=rows,
        rollback=rollback,
    )
    args.dest.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
