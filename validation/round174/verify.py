"""Audit the recorded M5 checks offline using Python's standard library."""

from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1] / "evidence/round174"
TOTALS = dict(U01=100, U02=100, U03=50, U04=50, U07=100)
ROUNDS = range(174, 204)
ROWS = [2] * 12 + [1, 1, 2, 2, 4] + [3] * 9 + [8] * 4
CALLS = [2] * 6 + [
    4,
    4,
    6,
    6,
    6,
    6,
    30,
    10,
    2,
    6,
    28,
    3,
    3,
    3,
    3,
    6,
    6,
    3,
    3,
    18,
    8,
    16,
    8,
    16,
]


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
    assert final["seed"] == 203033
    prior_runs = read(REPORT / "previous.json")
    assert prior_runs["software"] == replay["software"]
    assert [(item["round"], item["placement"]) for item in prior_runs["results"]] == [
        (r, mode) for r in range(144, 174) for mode in ("source", "dynamic")
    ]
    assert all(
        0 <= item["max_error"] < 3e-5 and item["calls"]
        for item in prior_runs["results"]
    )

    before = read(REPORT / "before.json")
    old = REPORT.parent / "round144"
    prior = read(old / "m5.json")
    assert before["software"] == prior["software"] and not before["implicit_fallback"]
    assert (
        len(before["first_result"]) == 7
        and before["first_result"]["involution"] == "passed"
    )
    assert sum(v == "passed" for v in before["first_result"].values()) == 1
    assert (
        replay["manifest_sha256"]
        == sha256((HERE / "inputs.json").read_bytes()).hexdigest()
    )
    for name in ("m5", "validation", "generate"):
        assert replay["software"] == read(REPORT / f"{name}.json")["software"]
    assert replay["native"]["torch"] == "2.14.0"
    assert replay["native"]["runtime_sha256"] == replay["software"]["runtime_sha256"]
    assert (
        read(REPORT / "m5.json")["fastwan"]["video_sha256"]
        == prior["fastwan"]["video_sha256"]
    )
    tests = read(REPORT / "validation.json")
    assert (
        not tests["implicit_fallback"]
        and tests["compatibility_runtime"] == final["runtime"]
    )
    for key in ("tests", "wheel-tests"):
        assert tests["checks"][key].startswith("Ran 709 tests ")
    generation = read(REPORT / "generate.json")
    control = read(old / "generate.json")
    assert generation["checkpoint"] == control["checkpoint"]
    for mode in ("reserve", "packed"):
        item = generation[mode]
        assert (
            len(item["generated"]) == 32
            and item["generated"] == control["reserve"]["generated"]
        )
        assert item["logits_sha256"] == control["reserve"]["logits_sha256"]
        assert bool(item["calls"].get("linear/packed")) == (mode == "packed")
    for r, n, calls, run in zip(ROUNDS, ROWS, CALLS, runs, strict=True):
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
                assert item["suite"] == ("U04" if r < 200 else "U03")
                assert item["topic"] == ref["topic"] and len(item["rows"]) == n
                counts = item["counts"]
                assert counts["compiler/llvm_metal"] == calls
                if r < 191:
                    assert counts["cupy/resident_launch"] == calls
                if r in (195, 196):
                    assert counts["stream/native_wait"] >= 9
                if r in (186, 187):
                    ids = item["rows"][0]["top5"]
                    assert len(set(ids)) == 5 and ids == ref["rows"][0]["top5"]
                if r == 190:
                    assert [
                        (v["depth"], v["calls"], len(v["errors"]))
                        for v in item["rows"][2:]
                    ] == [(26, 9, 4), (50, 17, 4)]
                for ix, row in enumerate(item["rows"]):
                    if r == 202 and ix >= 6:
                        assert (
                            row["shape"] == [1, 8, 12, 72]
                            and row["upstream_mismatches"] > 0
                        )
                        continue
                    errors = row["errors"]
                    assert errors and all(0 <= v <= 3e-5 for v in errors)
                    worst = max(worst, *errors)
                    if r >= 191:
                        assert max(errors) == 0
        status = "6 pass, 2 mismatches" if r == 202 else "Pass"
        error = "0 (square only)" if r == 202 else f"{worst:.3g}"
        print(f"| {r} | {ref['suite']} | {ref['topic']} | {n} | {error} | {status} |")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    if len(sys.argv) > 1:
        save_runs(Path(sys.argv[1]))
    else:
        audit()
