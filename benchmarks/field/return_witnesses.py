"""Numerical controls and unforced SM89 return probes for the residual panel."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

import metalport
from benchmarks.field.binary import PANELS, cases, snapshot
from benchmarks.field.return_guards import load
from benchmarks.field.sm89_continuations import offsets, run
from benchmarks.field.sm89_paths import reach
from metalport.compiler import use_compiler


def inputs(tests, p, i):
    if i in (56, 122):
        # Unit correlation windows, displaced by up to two pixels.
        # Accumulate by output coordinate, independently of the CUDA input loop.
        for k, d, pad in [(1, 1, 0), (1, 2, 0), (1, 1, 1)]:
            h, w, c = 5, 6, 2
            rad = k // 2
            oh, ow = h + 2 * (pad - rad - d), w + 2 * (pad - rad - d)
            oc = (2 * d + 1) ** 2
            f = (torch.arange(h * w * c).reshape(h, w, c) % 9 - 4).float()
            ft = torch.nn.functional.pad(f, (0, 0, pad, pad, pad, pad))
            dy = (torch.arange(oc * oh * ow).reshape(oc, oh, ow) % 5 - 2).float()
            out = torch.zeros(c, h, w)
            for t in range(oc):
                dx, dy0 = t % (2 * d + 1) - d, t // (2 * d + 1) - d
                for y in range(oh):
                    for x in range(ow):
                        for v in range(k):
                            for u in range(k):
                                a, b = y + v + d, x + u + d
                                a2, b2 = a + dy0, b + dx
                                if i == 122:
                                    a, b, a2, b2 = a2, b2, a, b
                                if pad <= a < pad + h and pad <= b < pad + w:
                                    out[:, a - pad, b - pad] += ft[a2, b2] * dy[t, y, x]
            yield (
                [
                    0,
                    torch.zeros_like(out),
                    c,
                    h,
                    w,
                    dy,
                    oc,
                    oh,
                    ow,
                    ft,
                    pad,
                    k,
                    d,
                    1,
                    1,
                ],
                {1: out / (k * k * c)},
                (1,),
                (64,),
            )
    if i == 83:
        # One tile is enough for every output row. A wide block length is a
        # legal size_t scalar here and does not require a wide backing buffer.
        for length in (2**32, 2**35 + 9):
            a, _, g, b = snapshot(tests[p][i][0])
            a[0] = a[0][:1].clone()
            a[2] = 1
            a[5] = length
            yield a, {1: a[0].expand_as(a[1]).contiguous()}, g, b
    if i == 62:
        for w in (5, 3, 1, 19):
            x = torch.zeros(2, 3, 3, w)
            y = torch.full((2, 3), 2.0**44)
            yield (
                [6, w, 3, 3, x, y],
                {4: x + y[:, :, None, None] / (w * 3)},
                (1,),
                (64,),
            )
    if i == 139:
        for w in [4, 6]:
            n = 11
            vals, idx = torch.randn(
                n, w, generator=torch.Generator().manual_seed(88221 + w)
            ).sort(1)
            vals *= 2.0**40
            yield (
                [
                    vals,
                    idx,
                    torch.zeros(n, dtype=torch.long),
                    torch.zeros(n, 2, dtype=torch.long),
                    torch.zeros(n),
                    False,
                    n,
                    w,
                    w,
                    2.0,
                    -80.0,
                ],
                {
                    3: idx[:, w // 2 - 1 : w // 2 + 1],
                    4: vals[:, w // 2 - 1 : w // 2 + 1].mean(1),
                },
                (1,),
                (32,),
            )
    if i == 159:
        for power in (25, -22):
            a, ref, g, b = snapshot(tests[p][i][0])
            a[1].fill_(2.0**power)
            yield a, {12: torch.full_like(a[12], 2.0**power)}, g, b
    if i == 71:
        for power in (-55, -59):
            a, ref, g, b = snapshot(tests[p][i][0])
            a[1].zero_()
            a[1][0] = 2.0**power
            norm = a[1].square().sum(0).sqrt()
            yield a, {1: a[1] / norm, 2: (1 - a[1] / norm) / norm}, g, b
    if i == 137:
        for power in (-108, -115):
            a, ref, g, b = snapshot(tests[p][i][0])
            a[1].fill_(2)
            a[2].zero_()
            a[3].zero_()
            a[5] = 2.0**power
            hi = 0.75 * a[2] + 0.25 * a[1].square()
            gi = a[1] * ((a[3] + a[5]) / (hi + a[5])).sqrt()
            yield a, {1: 0.125 * gi, 2: hi, 3: 0.75 * a[3] + 0.25 * gi.square()}, g, b


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--both", action="store_true", help="Also test the machine-only fatbin"
    )
    args = parser.parse_args()
    assert __debug__ and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    tests = {p: cases(p, 181039) for p in PANELS}
    results = []
    hashes = {
        (r["panel"], r["id"]): r["sha256"]
        for r in load("../local30/214-returns")["rows"]
    }
    with use_compiler(), metalport.enable("mps") as state:
        for p, ids in [
            ("primary", [56, 122, 83, 62, 139]),
            ("reserve", [159, 71, 137]),
        ]:
            for i in ids:
                path = Path(f".cache/binary/{p}/{i}.cubin")
                raw = path.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                assert sha == hashes[p, i]
                pcs = offsets(raw)
                trials = list(inputs(tests, p, i))
                errors = run(path, state, trials)
                print(p, i, errors, flush=True)
                checks = {}
                if args.both:
                    from benchmarks.field.binary import launch, prepare

                    native = path.with_suffix(".native.fatbin")
                    op = prepare(native, "sass", state)
                    checks = dict(
                        sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                        runs=[launch(op, state, p, i, [test]) for test in trials],
                    )
                probes = [
                    reach(path, pcs.index(r["continuation"]), state, trials)
                    for r in load("guards")
                    if (r["panel"], r["id"]) == (p, i)
                ]
                print(probes, flush=True)
                results.append(
                    dict(
                        panel=p,
                        id=i,
                        sha256=sha,
                        errors=errors,
                        native=checks,
                        probes=probes,
                    )
                )
    args.dest.write_text(
        json.dumps(
            dict(torch=torch.__version__, implicit_fallback=False, rows=results),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
