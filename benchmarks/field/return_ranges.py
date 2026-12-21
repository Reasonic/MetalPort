"""Exercise remaining SM89 helper branches with finite range controls."""

import json
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler
from benchmarks.field.binary import cases, snapshot, PANELS
from benchmarks.field.sm89_continuations import run, offsets
from benchmarks.field.sm89_paths import reach
from benchmarks.compatibility.fetch import digest
import argparse


def make(tests, p, i):
    if i in (39, 68, 128):
        for offset in (0.0, 0.5):
            a, ref, g, b = snapshot(tests[p][i][0])
            if i == 128:
                # Coincident ROI corners sample opposite ends of the image.
                a[2].fill_(float(bool(offset)))
                end = slice(-1, None) if offset else slice(0, 1)
                ref = {11: a[1][:, :, end, end].expand_as(a[11]).contiguous()}
            else:
                a[16] = offset
                # A constant field is invariant to interpolation.
                value = 2.0 ** (49 if offset else -49)
                a[0].fill_(value)
                a[1].fill_(-7)
                ref = {1: torch.full_like(a[1], value)}
            yield a, ref, g, b
        return
    if i in (24, 89, 101):
        for power in (-40, 40):
            scale = 2.0**power
            a, ref, g, b = snapshot(tests[p][i][0])
            if i == 89:
                h, w = a[5:7]
                a[1].zero_()
                a[7] = scale
                a[9].fill_(max(scale, 1 / scale))
                a[11].fill_(scale)
                yy, xx = torch.meshgrid(
                    torch.arange(h) * 4 + 2, torch.arange(w) * 4 + 2, indexing="ij"
                )
                dx = max(1.0, scale**2) * 0.5
                dy = max(1.0, scale**-2) * 0.5
                ref = {
                    15: torch.stack(
                        [
                            (xx - dx).clamp_min(0),
                            (yy - dy).clamp_min(0),
                            (xx + dx).clamp_max(w * 4 - 1),
                            (yy + dy).clamp_max(h * 4 - 1),
                        ],
                        -1,
                    )
                }
            elif i == 101:
                a[1][:, :3] *= scale
                for j in range(3, 12):
                    a[j] *= scale
                ref[17][:, 0] = a[1]
            else:
                a[1] = 2.0 ** (40 if power > 0 else 60)
                a[3].zero_()
                diag = torch.tril_indices(a[0], a[0])
                target = a[6].clone()
                target[0] += 0.5
                ref = {5: a[5] + (diag[0] == diag[1]).float(), 6: target}
            yield a, ref, g, b
        return
    for power in (0, -55, 59, 118, 127):
        a, _, g, b = snapshot(tests[p][i][0])
        v = 2.0**power if power else 0.0
        if i == 105 and power == 127:
            continue
        if p == "primary":
            if i == 134:
                a[1].fill_(v)
                a[0].fill_(v**0.5)
                ref = {5: -a[0].sum((0, 2)) / (a[1] + 1e-5).sqrt()}
            if i == 197:
                a[3].fill_(v)
                a[1].fill_(v**0.5)
                ref = {
                    1: (a[1] - a[2][None, :, None])
                    / (a[3] + 1e-5).sqrt()[None, :, None]
                }
            if i == 105:
                a[1].fill_(-float(abs(power) * 3))
                ref = {0: a[1].double().sigmoid().float()}
            if i == 62:
                a[5].fill_(v)
                ref = {4: a[4] + a[5][:, :, None, None] / (a[1] * a[2])}
        else:
            if i == 87:
                a[7].fill_(v)
                a[1].fill_(1)
                ref = {0: a[2] + a[1].float() * (v / 127) * a[6] / 127 + a[3]}
            if i == 5:
                a[7].fill_(v)
                a[5].zero_()
                ref = {8: -0.5 * (1 - a[7].sqrt()).relu() / (a[7].sqrt() + 1e-4) * a[6]}
            if i == 137:
                a[1].fill_(0.125)
                a[3].fill_(v)
                a[2].fill_(v if power < 118 else 1.0)
                hi = 0.75 * a[2] + 0.25 * a[1].square()
                gi = a[1] * ((a[3] + 0.01) / (hi + 0.01)).sqrt()
                ref = {1: 0.125 * gi, 2: hi, 3: 0.75 * a[3] + 0.25 * gi.square()}
            if i == 102:
                a[3].fill_(v)
                a[9].fill_(v**0.5)
                ref = {
                    9: a[9] / (a[3] + 0.00001).sqrt()
                    + (2 * a[5] * (a[1] - a[2]) + a[4]) / a[8]
                }
        yield (a, ref, g, b)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    tests = {p: cases(p, 181039) for p in PANELS}
    orig = json.load(open("evidence/field/local30/214-returns.json"))
    out = []
    with use_compiler(), metalport.enable("mps") as state:
        for row in orig["rows"]:
            p, i = row["panel"], row["id"]
            if i not in (
                [39, 62, 68, 89, 101, 105, 128, 134, 197]
                if p == "primary"
                else [5, 24, 87, 102, 137]
            ):
                continue
            path = Path(".cache/binary") / p / f"{i}.cubin"
            assert digest(path.read_bytes()) == row["sha256"]
            batch = list(make(tests, p, i))
            errs = []
            good = []
            rejected = []
            for j, trial in enumerate(batch):
                try:
                    errs += run(path, state, [trial])
                except AssertionError as e:
                    if (
                        i != 105
                        or str(e) != "Metal launch rejected: wide arithmetic range"
                    ):
                        raise
                    print("rejected", i, j, str(e)[:170], flush=True)
                    rejected.append([j, str(e)[:170]])
                else:
                    good.append(trial)
            if i in (39, 68, 128):
                assert all(x == 0.0 for x in errs)
            batch = good
            pcs = offsets(path.read_bytes())
            hits = [
                reach(path, pcs.index(s["continuation"]), state, batch)
                for s in row["sites"]
                if not any(s["taken"])
            ]
            print(i, errs, hits, flush=True)
            out.append(
                dict(
                    panel=p,
                    id=i,
                    sha256=row["sha256"],
                    errors=errs,
                    probes=hits,
                    rejected=rejected,
                )
            )
    args.dest.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
