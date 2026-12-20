"""Compare SM89 control flow results against the preceding 183 passing IDs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .sm89_loops import LENGTHS
from .verify import runtime
from .verify_binary import verify
from .verify_sm89_gaps import FOLDER, VERSIONS, entries

REPORTS = FOLDER.parent / "sm89-loops"


def audit(version, root=None):
    def load(name):
        return json.loads((REPORTS / f"{name}-{version}.json").read_bytes())

    full, stress, order = map(load, ("binary", "sm89_loops", "binary_order"))
    for report in (full, stress, order):
        assert (
            report["software"] == full["software"]
            and report["software"]["torch"] == version
        )
        runtime(report)
    assert full["seed"] == 984173 and order["repeat"] == 256
    totals = verify(full, root, atomic_order=order)
    old = json.loads((FOLDER / f"sm89-{version}.json").read_bytes())
    assert old["seed"] == full["seed"]
    prev, now = entries(old), entries(full)
    assert prev.keys() == now.keys() and len(now) == 400
    before = set()
    passed = set()
    failures = Counter()
    for k, r in now.items():
        assert r["sha256"] == prev[k]["sha256"] and r["entry"] == prev[k]["entry"]
        for result in r["results"].values():
            if "rejected" not in result:
                assert 0 <= result["max_abs"] <= 3e-5
        prior = prev[k]["results"]["cubin"].get("rejected")
        if not prior:
            before.add(k)
        if "rejected" not in r["results"]["cubin"]:
            passed.add(k)
            if prior:
                failures[prior] += 1
                assert r["results"]["cubin"]["max_abs"] == 0
    assert len(before) == 183 and len(passed) == 201 and before < passed
    assert failures == {
        "Unexpected SASS branch count": 7,
        "Invalid SASS loop target": 11,
    }
    expected = {("primary", 52), ("primary", 173)} | {
        ("reserve", i) for i in (49, 54, 79, 84, 126, 136, 183, 198)
    }
    assert expected <= passed - before
    assert stress["sha256"] == {
        f"{p}/{i}.{kind}": now[p, i]["sha256"][kind]
        for p, i in expected
        for kind in ("cubin", "native.fatbin")
    }
    assert stress["seed"] == 812143 and len(stress["rounds"]) == 200
    assert {(r["panel"], r["id"], r["length"]) for r in stress["rounds"]} == {
        (p, i, n) for p, i in expected for n in LENGTHS
    }
    for r in stress["rounds"]:
        assert r["results"] == {
            kind: dict(launches=1, guards=1, max_abs=0)
            for kind in ("cubin", "native.fatbin")
        }
    print(
        version,
        totals,
        "retained",
        len(before),
        "added",
        len(passed - before),
        "stress",
        len(stress["rounds"]),
    )
    return runtime(full), passed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="Also rehash the local binaries")
    args = p.parse_args()
    if not __debug__:
        p.error("Run with assertions enabled")
    left, right = [audit(version, args.root) for version in VERSIONS]
    assert left == right
