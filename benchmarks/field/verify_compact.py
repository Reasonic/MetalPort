"""Audit paired replay, derivative, binary and generation evidence offline."""

import json
from pathlib import Path

from benchmarks.field.compact import OPS, VIEWS
from benchmarks.field.composed import FORMS, MODIFIERS
from benchmarks.field.verify import runtime
from benchmarks.field.verify_binary import verify

ROOT = Path(__file__).resolve().parents[2] / "evidence/field"
PRIOR = "66e2a40bb58ca164f2c0d00c417a18cac9f2e902c5a669a9ca6ca7aeaa855035"


def report(name, version, folder="compact"):
    data = json.loads((ROOT / folder / f"{name}-{version}.json").read_bytes())
    assert data["software"]["torch"] == version
    return data


def panel(version, sha):
    cases = [("U11", op, v) for v in VIEWS for op in OPS]
    cases.extend(("U07", op, v) for v in FORMS for op in MODIFIERS)
    assert len(set(cases)) == len(cases) == 200
    maxima = [0.0] * 3
    for name, seed in (("before", 682309), ("panel", 682309), ("second", 901037)):
        d = report(name, version)
        runtime(d, PRIOR if name == "before" else sha)
        assert d["seed"] == seed
        for i, (row, (item, op, layout)) in enumerate(
            zip(d["rounds"], cases, strict=True), 1
        ):
            base = dict(number=i, item=item, operation=op, layout=layout)
            if name == "before":
                assert row["reason"] and row == dict(
                    base, error="Unsupported", reason=row["reason"]
                )
            elif item == "U11":
                assert row == dict(base, valid=8, rollback=8)
            else:
                errors = row["max_abs"]
                assert row == dict(base, max_abs=errors) and len(errors) == 3
                assert all(0 <= x <= 3e-5 for x in errors)
                maxima = list(map(max, maxima, errors))
    print(version, "200 rejected, 200 passed twice. Peak errors", maxima)


def binaries(version, sha, root):
    current = report("sm89", version)
    past = report("sm89", version, "continuity")
    order = report("order", version)
    for data in (current, order):
        runtime(data, sha)
    assert order["repeat"] == 256
    assert past["seed"] == current["seed"] == 984173
    totals = verify(current, root, atomic_order=order)
    assert (
        totals["cubin"] == 127
        and totals["launches"] == 2926
        and totals["guards"] == 3341
    )

    def rows(data):
        for batch in data["rounds"]:
            yield from batch["rows"]

    accepted = set()
    previous = set()
    for old, new in zip(rows(past), rows(current), strict=True):
        for key in ("panel", "id", "entry", "sha256"):
            assert old[key] == new[key]
        key = (new["panel"], new["id"])
        for row, group in ((old, previous), (new, accepted)):
            if "rejected" not in row["results"]["cubin"]:
                group.add(key)
        for result in new["results"].values():
            if "rejected" not in result:
                assert result["max_abs"] <= 3e-5
    assert len(previous) == 72 and previous < accepted and len(accepted) == 127
    print(version, "SM89 retained 72 and added", len(accepted - previous))
    pairs = report("pairs", version)
    runtime(pairs, sha)
    assert pairs["seed"] == 410873 and len(pairs["rounds"]) == 200
    entries = {(r["panel"], r["id"]): r["results"] for r in rows(current)}
    offsets = []
    launches = guards = 0
    for i, group in enumerate(pairs["rounds"]):
        assert (
            set(group) == {"number", "primary", "reserve"} and group["number"] == i + 1
        )
        for panel in ("primary", "reserve"):
            result = group[panel]
            raw = entries[panel, i]["cubin"]
            if (panel, i) in accepted:
                assert result["route"] == "sass" and result["rejected_offsets"] in (
                    2,
                    3,
                )
                offsets.append(result["rejected_offsets"])
            else:
                assert result["route"] == "ptx" and result["reason"] == raw["rejected"]
            assert result["launches"] == entries[panel, i]["plain.fatbin"]["launches"]
            assert 0 <= result["max_abs"] <= 3e-5 and result["guards"] > 0
            launches += result["launches"]
            guards += result["guards"]
    assert len(offsets) == 127 and offsets.count(3) == 19
    assert (launches, guards) == (806, 929)
    print(version, "200 pairs,", sum(offsets), "bad offsets rejected")
    return accepted


def decode(version, sha):
    seed, capacity, steps, total = (
        (82398, 128, 72, 1095) if version == "2.9.1" else (82218, 256, 24, 375)
    )
    for name in ("fused", "automatic"):
        auto = name == "automatic"
        d = report(name, version)
        runtime(d, sha)
        assert (d["seed"], d["capacity"], d["steps"]) == (seed, capacity, steps)
        assert (
            d["auto"] is auto
            and d["journal"]
            and d["dtype"] == "float32"
            and d["impl"] == "sdpa"
        )
        (row,) = d["rows"]
        assert row["name"] == "neo" and row["passed"] is auto
        runs = row["runs"]
        assert len(runs) == 8 and sum(r["total"] for r in runs) == total
        assert sum(r["matched"] for r in runs) == total - int(not auto)
        if auto:
            assert all(
                r["exact"] == steps + 1 and r["errors"] == [0, 0, 0] for r in runs
            )
        print(version, name, sum(r["matched"] for r in runs), "/", total)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Rehash the binary fixtures")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    sha = runtime(report("panel", "2.9.1"))
    assert sha != PRIOR
    matched = []
    for v in ("2.9.1", "2.14.0"):
        panel(v, sha)
        matched.append(binaries(v, sha, args.root))
        decode(v, sha)
    assert matched[0] == matched[1]
