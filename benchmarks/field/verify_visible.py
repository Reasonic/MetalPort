"""Audit the 50 paired U07 and U11 checks without a GPU."""

import argparse
from collections import Counter
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def verify(data):
    before, a, b = (data[k] for k in ("baseline", "main", "alternate"))
    assert all(r["implicit_fallback"] is False for r in (before, a, b))
    assert (
        before["software"]["runtime_sha256"]
        != a["software"]["runtime_sha256"]
        == b["software"]["runtime_sha256"]
    )
    assert (
        before["software"]["torch"] == a["software"]["torch"] != b["software"]["torch"]
    )
    rows = before["rows"]
    assert len(rows) == len({r["name"] for r in rows}) == 50
    assert Counter(r["group"] for r in rows) == dict(
        state=12, sparse=8, weights=11, reductions=11, models=8
    )
    assert {r["name"] for r in rows if r["group"] == "models"} == set(
        read(Path(__file__).with_name("visible-lock.json"))
    )
    for base, left, right in zip(rows, a["rows"], b["rows"], strict=True):
        assert (
            base["passed"] is False
            and base["error"] == "Unsupported"
            and base["detail"]
        )
        for r in (left, right):
            assert (base["group"], base["name"]) == (r["group"], r["name"])
            assert r["passed"] and r["replays"] == 5 and r["calls"] == 5 * r["sites"]
            assert 0 <= r["max_relative"] < 1e-4
            if r["group"] == "state":
                assert r["rollback"] == 5 and r["comparisons"] == 10
            if r["group"] == "models":
                states = 2 if r["name"] in ("flan", "bart") else 1
                assert r["weights"] == 5 * (r["outputs"] - states)
                assert r["comparisons"] == 5 * r["outputs"]
            elif r["group"] != "reductions" and r["name"] != "scores":
                assert r["weights"] == 5
        assert left["calls"] == right["calls"]
    for d in (a, b):
        assert sum(r["calls"] for r in d["rows"]) == 675
        assert sum(r["weights"] for r in d["rows"]) == 575
    print("50 paired cases, 500 replays, 1350 fused calls, 120 rollback checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combine", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("evidence/field/visible.json")
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    if args.combine:
        data = {
            k: read(args.combine / f"{k}.json")
            for k in ("baseline", "main", "alternate")
        }
        verify(data)
        args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        verify(read(args.report))
