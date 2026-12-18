"""Join paired runs and check that every counted case failed before it passed."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from benchmarks.field.verify import runtime


def combine(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    rounds = []
    builds = {}
    for prior, current, other in (
        ("beforereg", "afterreg", "afterreg29"),
        ("before", "after", "afteralt"),
    ):
        a, b, c = map(read, (prior, current, other))
        assert runtime(a) != runtime(b) == runtime(c)
        assert (
            a["software"]["torch"] == b["software"]["torch"] != c["software"]["torch"]
        )
        for key, record in [(prior, a), (current, b)]:
            builds[key] = record["software"]
        for old, new, second in zip(
            a["results"], b["results"], c["results"], strict=True
        ):
            assert old["name"] == new["name"] == second["name"]
            assert old["passed"] is False and new == second and new["passed"] is True
            assert old["error"] in ("Unsupported", "AttributeError", "AssertionError")
            reason = re.sub(" at 0x[0-9a-fA-F]+", "", old["detail"])
            rounds.append(
                dict(
                    number=len(rounds) + 1,
                    name=new["name"],
                    baseline=reason,
                    passed_both=True,
                    checks_per_build=new["checks"],
                )
            )
    models = []
    for old, new, other in zip(
        read("beforemodels"), read("aftermodels"), read("altmodels"), strict=True
    ):
        assert new == other
        assert (
            old["name"] == new["name"]
            and old["sha256"] == new["sha256"]
            and old["passed"] == 0
        )
        models.append(dict(**new, baseline=old["error"], passed_both=True))
    return dict(
        base_commit="a9dcd66",
        software=builds,
        implicit_fallback=False,
        rounds=rounds,
        models=models,
    )


def verify(data):
    assert data["implicit_fallback"] is False
    rows = data["rounds"]
    assert len({r["name"] for r in rows}) == len(rows) == 50
    assert Counter(r["name"].split("/")[0] for r in rows) == dict(
        P09=2, U01=6, U04=12, U07=10, U11=14, U17=6
    )
    for j, r in enumerate(rows, 1):
        assert r["number"] == j and r["baseline"] and r["passed_both"] is True
        assert r["checks_per_build"] > 0
    assert len(data["models"]) == len({m["name"] for m in data["models"]}) == 7
    for model in data["models"]:
        assert re.fullmatch("[a-f0-9]{64}", model["sha256"])
        assert (
            model["passed"] == 3 and model["baseline"] and model["passed_both"] is True
        )
    hashes = {key: value["runtime_sha256"] for key, value in data["software"].items()}
    assert (
        hashes["before"] == hashes["beforereg"] != hashes["after"] == hashes["afterreg"]
    )
    print("50 before/after cases, 7 pretrained models, 42 replays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combine", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("evidence/field/portfolio.json")
    )
    a = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    if a.combine:
        data = combine(a.combine)
        verify(data)
        a.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        verify(json.loads(a.report.read_bytes()))
