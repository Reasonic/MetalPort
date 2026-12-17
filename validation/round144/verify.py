"""Audit the recorded M5 checks offline using Python's standard library."""

from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1] / "evidence/round144"
TOTALS = dict(U01=100, U02=100, U03=50, U04=50, U07=100)
ROUNDS = range(144, 174)
ROWS = [3] * 11 + [6, 3, 3, 2, 2, 2, 8, 4, 4, 2, 2, 1, 2, 2, 2, 1, 1, 1, 1]


def read(path):
    return json.loads(path.read_text())


def summarize(full):
    report = {k: v for k, v in full.items() if k != "suites"}
    assert not full["implicit_fallback"] and full["suites"].keys() == TOTALS.keys()
    suites = {}
    for k, n in TOTALS.items():
        suite = full["suites"][k]
        rows = suite["rows"]
        assert suite["met"] and suite["passes"] == len(rows) == n
        assert all(
            row["passed"] and row["calls"] > 0 and 0 <= row["error"] < float("inf")
            for row in rows
        )
        suites[k] = dict(passes=n, max_error=max(row["error"] for row in rows))
    return dict(**report, suites=suites)


def save_runs(folder):
    runs = []
    for r in ROUNDS:
        p = folder / f"{r}.json"
        result = summarize(read(p))
        assert result["seed"] == r * 1000 + 33
        runs.append(dict(round=r, sha256=sha256(p.read_bytes()).hexdigest(), **result))
    (REPORT / "rounds.json").write_text(json.dumps(runs, indent=2) + "\n")


def audit():
    runs = read(REPORT / "rounds.json")
    replay = read(REPORT / "replay.json")
    final = summarize(read(REPORT / "compatibility.json"))
    assert final["seed"] == 173033
    assert len({run["runtime"] for run in runs}) == 10
    original = read(REPORT.parent / "round139/m5.json")
    before = read(REPORT / "before.json")
    assert (
        before["software"] == original["software"] and not before["implicit_fallback"]
    )
    assert len(before["first_rejection"]) == 10 and all(
        before["first_rejection"].values()
    )
    assert (
        read(REPORT / "m5.json")["fastwan"]["video_sha256"]
        == original["fastwan"]["video_sha256"]
    )
    tests = read(REPORT / "validation.json")
    assert (
        not tests["implicit_fallback"]
        and tests["compatibility_runtime"] == final["runtime"]
    )
    for key in ("tests", "wheel-tests"):
        assert tests["checks"][key].startswith("Ran 704 tests ")
    generation = read(REPORT / "generate.json")
    control = read(REPORT.parent / "round139/generate.json")
    assert generation["checkpoint"] == control["checkpoint"]
    for mode in ("reserve", "packed"):
        item = generation[mode]
        assert (
            len(item["generated"]) == 32
            and item["generated"] == control["reserve"]["generated"]
        )
        assert item["logits_sha256"] == control["reserve"]["logits_sha256"]
        assert bool(item["calls"].get("linear/packed")) == (mode == "packed")
    assert (
        replay["manifest_sha256"]
        == sha256((HERE / "inputs.json").read_bytes()).hexdigest()
    )
    for name in ("m5", "validation", "generate"):
        assert replay["software"] == read(REPORT / f"{name}.json")["software"]
    for r, n, run in zip(ROUNDS, ROWS, runs, strict=True):
        assert run["round"] == r and run["seed"] == r * 1000 + 33
        for k in (
            "lock",
            "harness",
            "torch",
            "numpy",
            "artifacts",
            "implicit_fallback",
        ):
            assert run[k] == final[k]
        assert {k: s["passes"] for k, s in run["suites"].items()} == TOTALS
        ref = replay["source"][str(r)]["source"]
        worst = 0
        for build in ("source", "wheel"):
            for mode in ("source", "dynamic"):
                item = replay[build][str(r)][mode]
                assert item["round"] == r and item["mode"] == mode
                assert item["suite"] in TOTALS and item["suite"] == ref["suite"]
                assert item["topic"] == ref["topic"] and len(item["rows"]) == n
                key = "compiler/hf_flex" if r >= 170 else "compiler/llvm_metal"
                assert item["counts"] == ref["counts"] and item["counts"][key] > 0
                for row in item["rows"]:
                    errors = row.get(
                        "errors", row.get("max_logit_errors", [row.get("error")])
                    )
                    assert errors and all(0 <= v <= 3e-5 for v in errors)
                    worst = max(worst, *errors)
                    if r in (146, 150, 153, 154, 155, 156):
                        assert max(errors) == 0
                    if r == 155:
                        assert row["rollback"]
                    if r >= 170:
                        assert row["top1"] == 82 and row["calls"] == row["fused"] == 6
                        assert not row["fp32_mps"] and len(errors) == 3
        print(f"| {r} | {ref['suite']} | {ref['topic']} | {n} | {worst:.3g} | ✓ |")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    if len(sys.argv) > 1:
        save_runs(Path(sys.argv[1]))
    else:
        audit()
