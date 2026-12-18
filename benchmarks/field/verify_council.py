"""Audit the review ledger, optionally rebuilding it from paired runs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

# Number of distinct failures and input variants per failure.
PANEL = {
    "U01": (4, 3),
    "U02": (5, 2),
    "U03": (7, 3),
    "U04": (5, 2),
    "U07": (10, 3),
    "U11": (9, 3),
    "U16": (5, 2),
    "U17": (5, 2),
}


def combine(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    def panel(prefix):
        primary, ranks = read(prefix), read(prefix + "-ranks")
        assert primary["software"] == ranks["software"]
        assert primary["implicit_fallback"] is ranks["implicit_fallback"] is False
        return primary["software"], primary["rows"] + ranks["rows"]

    builds = {}
    builds["base"], old = panel("base")
    builds["main"], first = panel("main")
    builds["alternate"], second = panel("alternate")
    assert first == second
    rows = []
    for previous, result in zip(old, first, strict=True):
        assert previous["name"] == result["name"]
        assert "checks" not in previous and "error" not in result
        rows.append(
            dict(
                name=result["name"],
                error=previous["error"],
                baseline=previous["detail"].splitlines()[0],
                checks_per_build=result["checks"],
                passed_both=True,
            )
        )
    models = []
    for a, b, c in zip(*(read(key + "-models") for key in builds), strict=True):
        assert (
            a["name"] == b["name"] and a["sha256"] == b["sha256"] and a["passed"] == 0
        )
        assert b == c and "error" not in b
        models.append(dict(**b, baseline=a["error"], passed_both=True))
    routing = []
    for tag in ("tie0", "tie1", "tie2", "fourbase", "fourfix", "guard2", "guard4"):
        data = read(tag + "/rank-0")
        assert data["software"] == builds["base"]
        assert data["implicit_fallback"] is False and data["random_weights"] is True
        assert data["seed"] == 316000 and data["parameters"] == 30885248
        assert data["placement"] == "dynamic" and data["router"] == "sigmoid"
        prompts = data["prompts"]
        for i in range(1, data["world"]):
            assert read(f"{tag}/rank-{i}")["prompts"] == prompts
        assert all(p["match"] and p["predicted"] == p["reference"] for p in prompts)
        indices = [p["index"] for p in prompts]
        assert indices == list(range(data["offset"], data["offset"] + len(prompts)))
        routing.append(
            dict(
                world=data["world"],
                attention=data["attention"],
                compensated=data["compensated"],
                offset=data["offset"],
                prompts=len(prompts),
                tokens_match=True,
                max_relative=max(p["relative"] for p in prompts),
                changes=sum(len(p.get("route_changes", [])) for p in prompts),
            )
        )
    return dict(
        base_commit="b433272b72d6",
        software=builds,
        implicit_fallback=False,
        rounds=rows,
        models=models,
        baseline_routing=routing,
    )


def verify(data):
    assert data["implicit_fallback"] is False
    builds = data["software"]
    hashes = {k: v["runtime_sha256"] for k, v in builds.items()}
    assert all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values())
    assert hashes["base"] != hashes["main"] == hashes["alternate"]
    assert (
        builds["base"]["torch"]
        == builds["main"]["torch"]
        != builds["alternate"]["torch"]
    )
    rows = data["rounds"]
    assert len({r["name"] for r in rows}) == len(rows) == 50
    assert Counter(r["name"].split("/")[0] for r in rows) == {
        k: v[0] for k, v in PANEL.items()
    }
    for r in rows:
        item = r["name"].split("/")[0]
        assert r["error"] in ("Unsupported", "TypeError", "AttributeError")
        assert r["passed_both"] is True and r["baseline"]
        assert r["checks_per_build"] == PANEL[item][1]
    models = data["models"]
    assert len({m["name"] for m in models}) == len(models) == 7
    for m in models:
        assert re.fullmatch("[a-f0-9]{64}", m["sha256"])
        assert "aten.topk.default" in m["baseline"] and m["passed_both"] is True
        assert m["topk"] == 5 and m["passed"] == 3
    trials = data["baseline_routing"]
    assert {
        (t["world"], t["attention"], t["compensated"], t["offset"]) for t in trials
    } == {
        (w, "absorb", c, start)
        for w in (2, 4)
        for c, start in ((False, 81), (True, 81), (True, 96))
    } | {(2, "naive", False, 81)}
    assert len(trials) == 7
    for t in trials:
        assert t["tokens_match"] and t["prompts"] == (1 if t["offset"] == 81 else 16)
        assert (0 <= t["max_relative"] < 1e-4) is t["compensated"]
        assert t["changes"] == (0 if t["compensated"] else 1)
    print(
        "50 paired cases, 130 checks per build, 42 classifier replays, 7 routing trials"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combine", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("evidence/field/council.json")
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    data = (
        combine(args.combine) if args.combine else json.loads(args.report.read_bytes())
    )
    verify(data)
    if args.combine:
        args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
