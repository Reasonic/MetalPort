"""Recheck every residual continuation over independent launch configurations."""

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import torch

import metalport
from metalport.compiler import sass, use_compiler

from .binary import held, numerical, oracles, reserve_checks, snapshot
from .return_guards import load
from .return_slice import ReturnSlice
from .sm89_continuations import layout, offsets, run


def panel(seed):
    torch.manual_seed(seed)
    out = defaultdict(list)
    for h, w in [(4, 7), (7, 9), (9, 11), (11, 13)]:
        for p, group, x in [
            ("primary", oracles.operators, (h, w)),
            ("primary", numerical.probes, (h + 6, w)),
            ("primary", numerical.layouts, (h, w, 2, 3, h, 32)),
            ("reserve", reserve_checks.probes, (h, w)),
            ("reserve", held.probes, (h, w, 3)),
        ]:
            for i, *args in group(x):
                out[p, i].append(snapshot(args))
    return out


def residual(folder):
    covered = []
    for version in ("2.9.1", "2.14.0"):
        rows = json.loads((folder / f"{version}.json").read_bytes())["rows"]
        covered.append(
            {
                (r["panel"], r["id"], s["continuation"])
                for r in rows
                for s in r["probes"]
                if any(s["taken"])
            }
        )
    assert covered[0] == covered[1]
    remaining = defaultdict(list)
    for r in load("guards"):
        p, i, c = r["panel"], r["id"], r["continuation"]
        if (p, i, c) not in covered[0]:
            remaining[p, i].append(c)
    return remaining


def monitor(src, locations, pcs, *, use_lane=False):
    # Every original launch returns to an aligned offset. Compare with
    # a dynamic block or thread ID smaller than every monitored address.
    index = "%tid.x" if use_lane else "%ctaid.x"
    lines = src.splitlines()
    word = max(int(x) for x in re.findall(r"%r(\d+)", src)) + 1
    assert word < int(re.search(r"%r<(\d+)>", src)[1])
    for pc in pcs:
        j = locations[pc][1]
        assert lines[j].endswith(f", {pc};")
        lines[j] = f"mov.u32 %r{word}, {index};\n" + lines[j].replace(
            f", {pc};", f", %r{word};"
        )
    return "\n".join(lines) + "\n"


def signature(test):
    a, _, g, b = test
    return dict(
        grid=g,
        block=b,
        args=[
            dict(shape=list(x.shape), dtype=str(x.dtype)) if torch.is_tensor(x) else x
            for x in a
        ],
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    assert __debug__ and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    seed = 377161
    tests = panel(seed)
    hashes = {
        (r["panel"], r["id"]): r["sha256"]
        for r in load("../local30/214-returns")["rows"]
    }
    rows = []
    with use_compiler(), metalport.enable("mps") as state:
        for (p, i), pcs in residual(args.folder).items():
            path = Path(f".cache/binary/{p}/{i}.cubin")
            raw = path.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == hashes[p, i]
            ir = sass.translate(raw)
            positions = layout(ir)
            assert list(positions) == offsets(raw)
            graph = ReturnSlice(ir)
            guards = [
                dict(continuation=c, reads=graph.read_set(positions[c][1])) for c in pcs
            ]
            trials = tests[p, i]
            print(p, i, len(trials), flush=True)
            assert trials and all(t[2][0] <= min(pcs) for t in trials)
            errors = run(path, state, trials)
            hits = run(path, state, trials, monitor(ir, positions, pcs), probe=True)
            assert not any(hits), (p, i, hits)
            rows.append(
                dict(
                    panel=p,
                    id=i,
                    sha256=hashes[p, i],
                    guards=guards,
                    errors=errors,
                    hit=hits,
                    launches=list(map(signature, trials)),
                )
            )
    dest = args.folder / f"panel-{torch.__version__}.json"
    dest.write_text(
        json.dumps(
            dict(
                seed=seed, torch=torch.__version__, implicit_fallback=False, rows=rows
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
