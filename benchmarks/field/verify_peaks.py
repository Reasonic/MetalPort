"""Check peak-gradient evidence with any failing inputs preserved."""

import argparse
from collections import Counter
import shlex
from pathlib import Path
import json

from .verify_decode import HERE, read, training

REPORT = HERE.parents[1] / "evidence/field/peaks.json"


def commands(path, tag, alt, baseline):
    def run(mod, output, *args):
        print(
            shlex.join(
                [
                    "python",
                    "-m",
                    "benchmarks.field." + mod,
                    str(path / output),
                    *map(str, args),
                ]
            )
        )

    print("export PYTORCH_ENABLE_MPS_FALLBACK=0")
    print(shlex.join(["mkdir", "-p", str(path)]))
    for key in (baseline, tag):
        print("# Select wheel", key)
        run(
            "score_training",
            f"{key}model{alt}.json",
            "--repeat",
            4,
            "--seed",
            30647,
            "--peak",
            "--fetch",
        )
        files = []
        for i, opts in enumerate(([], ["--extended"], ["--activations"], ["--decode"])):
            name = f"{key}mix{i}{alt}.jsonl"
            files.append(path / name)
            run(
                "gradients",
                name,
                "--peak",
                "--precise-scores",
                "--seed",
                3370010 + 1000 * i,
                "--count",
                100 if i == 3 else 400,
                *opts,
                *([] if key == baseline else ["--precise-trig"]),
            )
        if key == baseline:
            run("peak_control", f"{key}control{alt}.json", *files)
        run("peak_compare", f"{key}compare{alt}.json")
        if key != baseline:
            run(
                "peak_control",
                f"{key}control{alt}.json",
                path / f"{key}compare{alt}.json",
                "--comparison",
            )


def collect(path, tag):
    result = []
    for suffix in ("", "alt"):
        source = read(path / f"{tag}model{suffix}.json")
        assert source["peak"]
        record = dict(
            software=source["software"],
            transformers=source["transformers"],
            layers=training(source),
            panels=[],
        )
        for i in range(4):
            file = path / f"{tag}mix{i}{suffix}.jsonl"
            meta = read(file.with_suffix(".meta.json"))
            assert meta.pop("software") == source["software"]
            assert meta["implicit_fallback"] is False
            rows = [json.loads(line) for line in file.read_text().splitlines()]
            assert len(rows) == meta["samples"]
            assert all(
                r["seed"] == meta["seed"] + j and r["config"]["peak"]
                for j, r in enumerate(rows)
            )
            errors = [row for row in rows if "failure" in row]
            assert len(errors) == meta["failed"]
            assert all("errors" in row or "failure" in row for row in rows)
            record["panels"].append(
                dict(
                    **meta,
                    failures=errors,
                    modes=Counter(row["config"]["mode"] for row in rows),
                    dtypes=Counter(row["config"]["dtype"] for row in rows),
                    longest=max(row["config"]["n"] for row in rows),
                )
            )
        compare = read(path / f"{tag}compare{suffix}.json")
        assert compare["software"] == source["software"]
        record["comparison"] = compare["panels"]
        control = read(path / f"{tag}control{suffix}.json")
        assert control["software"] == source["software"]
        record["diagnostic"] = control["rows"]
        result.append(record)
    return result


def audit(data, baseline):
    assert len(data) == 2 and len({r["software"]["torch"] for r in data}) == 2
    assert len({r["software"]["runtime_sha256"] for r in data}) == 1
    for item in data:
        layers = item["layers"]
        assert layers["seed"] == 30647 and layers["repeat"] == 4
        assert [r["name"] for r in layers["rows"]] == ["flanbase", "t5base", "swinb"]
        assert [r["cases"] for r in layers["rows"]] == [20, 20, 192]
        assert max(max(r["worst_relative"]) for r in layers["rows"]) < 5e-4
        assert len(item["panels"]) == 4
        for i, r in enumerate(item["panels"]):
            assert r.get("precise_trig", False) == (not baseline)
            assert r["samples"] == (100 if i == 3 else 400)
            assert r["seed"] == 3370010 + i * 1000
            assert r["peak"] and r["precise_scores"] and not r["implicit_fallback"]
            assert (
                r["extended"] == (i == 1)
                and r["activations"] == (i == 2)
                and r["decode"] == (i == 3)
            )
            assert sum(r["modes"].values()) == sum(r["dtypes"].values()) == r["samples"]
            assert r["failed"] == len(r["failures"])
        comparisons = item["comparison"]
        assert len(comparisons) == 4
        for i, r in enumerate(comparisons):
            assert r["group"] == ("held" if i >= 2 else "mixed") and r["double"] == (
                i % 2 == 1
            )
            assert len(set(r["seeds"])) == len(r["seeds"]) == (240 if i >= 2 else 75)
            assert len({f["seed"] for f in r["failures"]}) == len(r["failures"])
            assert all(f["seed"] in r["seeds"] for f in r["failures"])
            if i >= 2:
                assert r["seeds"] == list(range(8500210, 8500450))
        failures = {f["seed"] for r in item["panels"] for f in r["failures"]}
        diagnosed = (
            failures
            if baseline
            else {
                f["seed"] for p in comparisons if not p["double"] for f in p["failures"]
            }
        )
        assert diagnosed == {d["seed"] for d in item["diagnostic"]}
        assert all(
            0 < d["changed_rows"] <= d["rows"] and d["largest_change"] > 0
            for d in item["diagnostic"]
        )
        assert {f["seed"] for f in comparisons[int(not baseline)]["failures"]} == {
            f["seed"]
            for r in item["panels"]
            for f in r["failures"]
            if f["config"]["mode"] == "gated"
        }
        print(
            item["software"]["torch"],
            sum(r["failed"] for r in item["panels"]),
            "failures in 1,300 mixed cases",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--combine", type=Path)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--tag", default="peak11")
    p.add_argument("--baseline", default="peak10")
    p.add_argument("--commands", type=Path)
    p.add_argument("--alternate", action="store_true")
    a = p.parse_args()
    assert __debug__
    if a.commands:
        commands(a.commands, a.tag, "alt" if a.alternate else "", a.baseline)
        raise SystemExit
    data = (
        dict(
            before=collect(a.combine, a.baseline),
            after=collect(a.combine, a.tag),
        )
        if a.combine
        else read(a.report)
    )
    audit(data["before"], True)
    audit(data["after"], False)
    for old, new in zip(data["before"], data["after"], strict=True):
        assert old["software"]["torch"] == new["software"]["torch"]
        assert old["software"]["runtime_sha256"] != new["software"]["runtime_sha256"]
        for x, y in zip(old["comparison"], new["comparison"], strict=True):
            assert x["seeds"] == y["seeds"]
    if a.combine:
        a.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
