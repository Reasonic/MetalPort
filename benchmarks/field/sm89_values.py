"""Probe exceptional operands in unmodified control flow on both SM89 layouts."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import torch

import metalport
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from benchmarks.compatibility.fetch import digest
from .binary import FORMATS, PANELS, cases, snapshot
from .sm89_continuations import offsets, run, shape_inputs
from .sm89_helpers import FIELD_SEED
from .sm89_paths import reach


def targets(tests):
    for i in (56, 122):
        a, r, g, b = snapshot(tests["primary"][i][0])
        a[5].zero_()
        yield "primary", i, (a, {1: torch.zeros_like(a[1])}, g, b)
    for i in (134, 180):
        a, r, g, b = snapshot(tests["primary"][i][0])
        a[0 if i == 134 else 1].zero_()
        yield "primary", i, (a, {5 if i == 134 else 14: torch.zeros_like(a[-1])}, g, b)
    a, r, g, b = snapshot(tests["primary"][152][0])
    a[0][0, 0] = 0
    r[0][0, 0] = 0
    yield "primary", 152, (a, r, g, b)
    a, r, g, b = snapshot(tests["primary"][197][0])
    a[1].copy_(a[2][None, :, None])
    yield "primary", 197, (a, {1: torch.zeros_like(a[1])}, g, b)
    a, r, g, b = snapshot(tests["primary"][139][-1])
    a[0].zero_()
    r[4][a[2] != a[7]] = 0.0
    yield "primary", 139, (a, r, (1,), (3,))
    for p, i, t in shape_inputs(tests):
        if p == "reserve" and i == 149:
            a, _, g, b = t
            a[1].zero_()
            yield p, i, (a, {14: torch.zeros_like(a[-1])}, g, b)
    a, r, g, b = snapshot(tests["reserve"][102][0])
    a[9].zero_()
    a[4].zero_()
    a[5].zero_()
    yield "reserve", 102, (a, {9: torch.zeros_like(a[9])}, g, b)
    # Orthogonal impulse columns give exact unit norms, with one column
    # scaled to exercise the square root's range checks.
    for c in (7, 13, 17):
        w = 11
        x = torch.zeros(c, w)
        for j in range(w):
            x[j % c, j] = 1.0
        x[0, 0] = 2.0**60
        norm = x.norm(dim=0)
        yield (
            "reserve",
            71,
            (
                [w, x, torch.zeros_like(x), 1, c, w],
                {1: x / norm, 2: (1.0 - x / norm) / norm},
                (1,),
                (16,),
            ),
        )
    a, r, g, b = snapshot(tests["reserve"][137][0])
    for j in (1, 2, 3):
        a[j].zero_()
    yield "reserve", 137, (a, {j: a[j] for j in (1, 2, 3)}, g, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    software = runtime_info(torch)
    tests = {p: cases(p, FIELD_SEED) for p in PANELS}
    by = defaultdict(list)
    for p, i, t in targets(tests):
        # Pre-fill pure outputs so returning early cannot pass a zero case.
        if (
            p == "primary"
            and i in (56, 122, 134, 139, 180)
            or p == "reserve"
            and i == 149
        ):
            for slot in t[1]:
                t[0][slot].fill_(-7)
        by[p, i].append(t)
    rows = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for (p, i), batch in by.items():
            pcs = offsets((args.root / p / f"{i}.cubin").read_bytes())
            for suffix in FORMATS[3:]:
                path = args.root / p / f"{i}.{suffix}"
                errors = run(path, state, batch)
                sites = [reach(path, j, state, batch) for j in range(len(pcs))]
                assert [s["continuation"] for s in sites] == pcs
                rows.append(
                    dict(
                        panel=p,
                        id=i,
                        layout=suffix,
                        sha256=digest(path.read_bytes()),
                        errors=errors,
                        sites=sites,
                    )
                )
                print(
                    p,
                    i,
                    suffix,
                    len(sites),
                    sum(any(s["taken"]) for s in sites),
                    flush=True,
                )
    assert software == runtime_info(torch)
    report = dict(
        software=software, implicit_fallback=False, seed=FIELD_SEED, rows=rows
    )
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
