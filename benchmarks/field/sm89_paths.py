"""Check which translated returns the field inputs actually exercise.

Use a fresh process. Instrument one inlined return at a time before the
Metal shader is built. A valid aligned continuation cannot equal an odd
byte address. Only the modified return should raise a device assertion.
"""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import metalport
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import sass, sass_calls, use_compiler
from metalport.runtime import Unsupported
from benchmarks.compatibility.fetch import digest
from .binary import cases, prepare, numerical, snapshot
from .sm89_replay import inventory
from .sm89_calls import EDGES, SEED, LANES, compare, sources, wide_inputs, WIDTHS
from .verify_sm89_gaps import entries

BLOCKS = 4096


def unary_sources():
    name, text = next((k, v) for k, v in sources() if k == "div_f32_linear")
    for op in ("rcp", "sqrt"):
        yield (
            name.replace("div", op),
            text.replace(name, name.replace("div", op)).replace(
                "div.rn.f32 %x3, %x1, %x2;", f"{op}.rn.f32 %x3, %x1;"
            ),
        )


def unary(root, state):
    checks = {}
    for name, text in unary_sources():
        path = root / (name + ".cubin")
        assert path.with_suffix(".ptx").read_text() == text
        data = path.read_bytes()
        assert len(sass._module(data)[5]) == 1
        op = prepare(path, "sass", state)
        rng = np.random.default_rng(SEED)
        before = state.counts["compiler/llvm_metal"]
        for j in range(BLOCKS):
            words = rng.integers(0, 2**32, size=LANES, dtype=np.uint32)
            if j == 0:
                words[: len(EDGES)] = EDGES
            x = words.view(np.float32)
            with np.errstate(all="ignore"):
                expected = np.sqrt(x) if name.startswith("sqrt") else np.float32(1) / x
            y = torch.zeros(len(x), device="mps", dtype=torch.float32)
            op(
                (1,),
                (len(x),),
                (cp.asarray(torch.from_numpy(x).to("mps")), 0, cp.asarray(y)),
            )
            compare(y.cpu().numpy(), expected)
        assert state.counts["compiler/llvm_metal"] - before == BLOCKS
        checks[name] = dict(
            ptx=digest(text), cubin=digest(data), comparisons=BLOCKS * LANES
        )
    return checks


def edge_cases(base):
    """Keep allocations small while crossing width and normalization thresholds."""

    yield from wide_inputs(WIDTHS[0], 17)
    for p, i, x, y, z in (
        ("primary", 15, 4, 0, 4),
        ("primary", 115, 1, 2, 3),
        ("primary", 123, 0, 1, 0),
        ("primary", 137, 2, 3, 4),
        ("reserve", 34, 0, 1, 0),
        ("reserve", 40, 5, 4, 5),
        ("reserve", 195, 0, 2, 3),
    ):
        args, _, grid, block = snapshot(base[p][i][0])
        d = args[y]
        d.fill_(2.0**-127)
        d.view(-1)[1::2] = 2.0**126
        column = d[:, None] if d.ndim == 1 else d
        args[x].copy_(column)
        if i == 195:
            args[1].fill_(1)
        yield p, i, (args, {z: args[x] / column}, grid, block)
    for p, i, x, output in (("primary", 168, 1, 2), ("reserve", 194, 0, 0)):
        args, _, grid, block = snapshot(base[p][i][0])
        v = args[x]
        v.fill_(2.0**-127)
        v.view(-1)[1::2] = 2.0**126
        expected = v.sqrt() if i == 168 else v.reciprocal()
        yield p, i, (args, {output: expected}, grid, block)
    for p, i in (("primary", 72), ("primary", 185), ("reserve", 7), ("reserve", 143)):
        args, _, grid, block = snapshot(base[p][i][0])
        for slot in (1, 2, 3):
            if torch.is_tensor(args[slot]):
                args[slot].zero_()
        slots = (1, 2) if p == "primary" else ((1,) if i == 7 else (1, 2, 3))
        yield p, i, (args, {k: torch.zeros_like(args[k]) for k in slots}, grid, block)
    for p, i, slot in (
        ("primary", 35, 4),
        ("primary", 50, 0),
        ("primary", 62, 5),
        ("reserve", 21, 0),
    ):
        args, _, grid, block = snapshot(base[p][i][0])
        args[slot].fill_(2.0**70)
        if i == 62:
            ref = {4: args[4] + args[5][:, :, None, None] / 12}
        elif i == 35:
            ref = {5: args[4].mean((2, 3))}
        else:
            ref = {3: args[0].clone()}
        yield p, i, (args, ref, grid, block)


def reach(path, site, state, tests):
    expand = sass_calls.expand
    altered = []

    def instrument(*args):
        words, edges, jumps, returns = expand(*args)
        pc = sorted(returns)[site]
        altered.append(returns[pc])
        returns[pc] |= 1
        return words, edges, jumps, returns

    with patch.object(sass_calls, "expand", instrument):
        op = prepare(path, "sass", state)
    # A split pointer can trigger a second lowering with grouped predicates.
    assert 1 <= len(altered) <= 2 and len(set(altered)) == 1
    outcomes = []
    for args in tests:
        try:
            numerical.check_launch(op.compiled, op, *args)
        except Unsupported as exc:
            assert "device assertion" in str(exc), str(exc)
            outcomes.append(True)
        else:
            outcomes.append(False)
    return dict(continuation=altered[0], taken=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = parser.parse_args()
    if args.emit:
        args.folder.mkdir(exist_ok=True, parents=True)
        for name, text in unary_sources():
            (args.folder / (name + ".ptx")).write_text(text)
        return
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    torch.set_num_threads(1)
    software = runtime_info(torch)
    full = json.loads(args.binary.read_bytes())
    assert software == full["software"]
    index = entries(full)
    base = {p: cases(p, full["seed"]) for p in ("primary", "reserve")}
    extra = {(p, i): t for p, i, t in edge_cases(base)}
    rows = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for (p, i), status, bodies, sites in inventory(args.root, index, index):
            if status != "pass" or not bodies:
                continue
            path = args.root / p / f"{i}.cubin"
            sha = digest(path.read_bytes())
            assert sha == index[p, i]["sha256"]["cubin"]
            tests = base[p][i].copy()
            error = None
            if (p, i) in extra:
                tests.append(extra.pop((p, i)))
                original = prepare(path, "sass", state)
                error = numerical.check_launch(original.compiled, original, *tests[-1])
                assert error == 0
            probes = [reach(path, k, state, tests) for k in range(sites)]
            print(p, i, sites, sum(any(r["taken"]) for r in probes), flush=True)
            rows.append(
                dict(panel=p, id=i, cubin=sha, extra_error=error, probes=probes)
            )
        assert not extra
        checks = unary(args.folder, state)
    assert runtime_info(torch) == software
    report = dict(
        software=software,
        implicit_fallback=False,
        seed=SEED,
        field_seed=full["seed"],
        rows=rows,
        unary=checks,
    )
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(checks)


if __name__ == "__main__":
    main()
