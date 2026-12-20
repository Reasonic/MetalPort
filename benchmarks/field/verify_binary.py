"""Audit binary coverage and every batch offline. Optionally rehash local fixtures."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from benchmarks.compatibility.fetch import digest
from benchmarks.field.corpus import LOCK, RESERVE
from benchmarks.field.verify import read, runtime


def _check_atomic_control(data, order, row, layouts):
    assert order["seed"] == data["seed"]
    assert order["software"]["torch"] == data["software"]["torch"]
    assert order["implicit_fallback"] is False
    assert type(order["repeat"]) is int and order["repeat"] > 1
    if "sha256" in order:
        assert order["sha256"] == {k: row["sha256"][k] for k in layouts}
    assert len(order["rows"]) == 4 * len(layouts)
    by_input = {(r["layout"], r["trial"]): r for r in order["rows"]}
    assert by_input.keys() == {(k, i) for k in layouts for i in range(4)}
    for (_, trial), sample in by_input.items():
        assert sample["forward"] is bool(trial % 2)
        histogram = sample["histogram"]
        assert len(histogram) == len(dict(histogram))
        assert all(
            0 <= error <= 3e-5 and type(count) is int and count > 0
            for error, count in histogram
        )
        assert sum(count for _, count in histogram) == order["repeat"]
    for layout in layouts:
        # A recorded maximum must be observable across all four launches.
        values = [dict(by_input[layout, i]["histogram"]) for i in range(4)]
        maximum = row["results"][layout]["max_abs"]
        assert all(min(histogram) <= maximum for histogram in values)
        assert any(len(values[i]) > 1 and maximum in values[i] for i in (0, 2))


def verify(data, root=None, *, atomic_order=None):
    runtime(data)
    assert data["manifests"] == [LOCK, RESERVE] and type(data["seed"]) is int
    assert len(data["rounds"]) == 50
    refs = {
        p: read(src)["rows"]
        for p, src in (("primary", "nvrtc"), ("reserve", "nvrtc-reserve"))
    }
    totals = Counter()
    ptx = ("plain.fatbin", "mixed.fatbin", "packed.fatbin")
    formats = (*ptx, "cubin", "native.fatbin")

    def check_hash(value, path):
        assert re.fullmatch("[0-9a-f]{64}", value)
        if root:
            assert digest((root / path).read_bytes()) == value

    for j, batch in enumerate(data["rounds"]):
        assert batch["number"] == j + 1 and len(batch["rows"]) == 8
        probe = batch["probe"]
        check_hash(probe["sha256"], f"probes/{j}.cubin")
        assert probe["corrupt_rejected"] == 2
        for result in [probe, probe["changed"]]:
            assert (result["launches"], result["guards"], result["max_abs"]) == (
                2,
                2,
                0,
            )
        for pos, row in enumerate(batch["rows"]):
            p = "primary" if pos < 4 else "reserve"
            i = 4 * j + pos % 4
            assert (row["panel"], row["id"], row["entry"]) == (
                p,
                i,
                refs[p][i]["entry"],
            )
            runs = row["results"]
            assert set(runs) == set(row["sha256"]) == set(formats)
            if atomic_order is not None and (p, i) == ("primary", 150):
                controlled = (
                    formats if "cubin" in atomic_order.get("sha256", {}) else ptx
                )
                if controlled == formats:
                    assert atomic_order["software"] == data["software"]
                _check_atomic_control(data, atomic_order, row, controlled)
            if not runs[ptx[0]] == runs[ptx[1]] == runs[ptx[2]]:
                # The strict, standalone audit still reports any difference.
                # Only a separately repeated atomic test can explain distinct
                # maxima for this input. All other metadata must match.
                assert atomic_order is not None and (p, i) == ("primary", 150)
                for suffix in ptx:
                    result = runs[suffix]
                    assert result == dict(runs[ptx[0]], max_abs=result["max_abs"])
            if runs["cubin"] != runs["native.fatbin"]:
                assert atomic_order is not None and (p, i) == ("primary", 150)
                assert controlled == formats
                assert runs["cubin"] == dict(
                    runs["native.fatbin"], max_abs=runs["cubin"]["max_abs"]
                )
            expected = {("primary", 150): 4, ("reserve", 58): 6}.get((p, i), 2)
            for suffix, result in runs.items():
                check_hash(row["sha256"][suffix], f"{p}/{i}.{suffix}")
                if "rejected" in result:
                    assert (
                        suffix not in ptx
                        and set(result) == {"rejected"}
                        and result["rejected"]
                    )
                    continue
                assert result["launches"] == expected and result["guards"] >= 1
                assert math.isfinite(result["max_abs"]) and result["max_abs"] >= 0
                totals[suffix] += 1
                totals["launches"] += expected
                totals["guards"] += result["guards"]
    assert all(totals[k] == 400 for k in ptx)
    assert totals["cubin"] == totals["native.fatbin"] >= 21
    assert dict(totals) == data["field_totals"]
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", type=Path, nargs="?", default=Path("evidence/field/binary.json")
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--atomic-order",
        type=Path,
        help="Use a matching repeated-launch control for primary 150 only",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    report = json.loads(args.report.read_bytes())
    order = None
    if args.atomic_order:
        order = json.loads(args.atomic_order.read_bytes())
        if "sha256" not in order or order["software"] != report["software"]:
            parser.error("Supply a hashed control from the same runtime")
    print(verify(report, args.root, atomic_order=order))
