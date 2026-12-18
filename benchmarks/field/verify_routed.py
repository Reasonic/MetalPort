"""Check a paired routing ledger without installing torch or downloading models."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def combine(root):
    results = {}
    for key in ("baseline", "primary", "alternate"):
        data = read(root / f"{key}.json")
        if key != "baseline":
            old = read(root / f"{key}-prior.json")
            assert (
                old["runtime"] == data["software"]
                and old["transformers"] == data["transformers"]
            )
            regression = []
            for row in old["trials"]:
                assert (
                    row["passed"]
                    and row["dynamic"]["replays"] == row["fusion"]["replays"] == 5
                )
                assert (
                    row["dynamic"]["rejected_invalid_batch"]
                    and row["fusion"]["rejected_invalid_batch"]
                )
                assert all(
                    e == 0 for call in row["dynamic"]["relative_errors"] for e in call
                )
                regression.append(
                    dict(
                        name=row["key"],
                        calls=row["fusion"]["fused_calls"],
                        replays=row["fusion"]["replays"],
                        max_relative=max(
                            max(call) for call in row["fusion"]["relative_errors"]
                        ),
                    )
                )
            data["regression"] = regression
        results[key] = data
    return dict(
        base_commit="f228d5cff2347aad8e59d6647ed8c44ce057f445",
        results=results,
        timing=read(root / "timing.json"),
    )


def verify(record):
    locked = read(Path(__file__).with_name("routing-lock.json"))
    results = record["results"]
    a, b, c = [results[k] for k in ("baseline", "primary", "alternate")]
    assert all(s["implicit_fallback"] is False for s in (a, b, c))
    assert (
        a["software"]["runtime_sha256"]
        != b["software"]["runtime_sha256"]
        == c["software"]["runtime_sha256"]
    )
    assert a["software"]["torch"] == b["software"]["torch"] != c["software"]["torch"]
    assert len(locked) == 7 and all(
        re.fullmatch("[a-f0-9]{64}", x["weights_sha256"]) for x in locked.values()
    )
    assert {x["name"] for x in a["rows"] if x["group"] == "models"} == set(locked)
    assert len({x["name"] for x in a["rows"]}) == len(a["rows"]) == 50
    assert Counter(x["group"] for x in a["rows"]) == dict(
        models=7, layout=10, sdpa=8, scores=9, sparse=8, guards=8
    )
    for old, first, other in zip(a["rows"], b["rows"], c["rows"], strict=True):
        assert not old["passed"] and old["detail"]
        if old["group"] == "guards":
            assert old["detail"].startswith("Unchecked route reached aten.")
        elif old["group"] == "models":
            assert old["sites"] == old["expected"] - 1
        else:
            assert old["error"] == "Unsupported"
        for r in (first, other):
            assert (old["name"], old["group"]) == (r["name"], r["group"])
            assert r["passed"] and r["expected"] == r["sites"] == old["expected"]
            assert r["replays"] == 5 and r["calls"] == 5 * r["sites"]
            assert r["selected"] == (5 if r["group"] in ("models", "sparse") else 0)
            assert r["rejected"] == (5 if r["group"] == "guards" else 0)
            assert len(r["errors"]) == (10 if r["group"] == "models" else 5)
            assert all(0 <= e < 1e-4 for e in r["errors"])
    for build in (b, c):
        assert sum(r["calls"] for r in build["rows"]) == 545
        reg = build["regression"]
        assert (
            len({r["name"] for r in reg}) == 10 and sum(r["calls"] for r in reg) == 780
        )
        assert all(r["replays"] == 5 and 0 <= r["max_relative"] <= 1e-4 for r in reg)
    timing = record["timing"]
    assert timing["software"] == b["software"] and timing["implicit_fallback"] is False
    assert len(timing["rows"]) == 4
    for r in timing["rows"]:
        assert len(r["unfused_ms"]) == len(r["fused_ms"]) == 20
        assert r["median_ms"] == [median(r[k]) for k in ("unfused_ms", "fused_ms")]
        assert r["ratio"] == r["median_ms"][0] / r["median_ms"][1]
    print(
        "50 paired cases, 500 replays, 1,090 fused calls, 80 rejected routes, 10 earlier models per build"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combine", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("evidence/field/routed.json")
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    data = combine(args.combine) if args.combine else read(args.report)
    verify(data)
    if args.combine:
        args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
