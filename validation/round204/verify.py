"""Audit the recorded M5 checks offline using Python's standard library."""

from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1] / "evidence/round204"
TOTALS = dict(U01=100, U02=100, U03=50, U04=50, U07=100)
ROUNDS = range(204, 234)
ROWS = [3] * 12 + [2] * 8 + [3] * 10
CALLS = [3] * 12 + [8, 8, 16, 12, 14, 8, 16, 14] + [12] * 3 + [3] * 7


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
    assert final["seed"] == 233033
    old = REPORT.parent / "round174"
    prior = read(old / "m5.json")
    before = read(REPORT / "before.json")
    assert before["software"] == prior["software"] and not before["implicit_fallback"]
    assert set(before["first_result"]) == {"neurons", "networks", "voxels"}
    assert all(v != "passed" for v in before["first_result"].values())
    assert (
        replay["manifest_sha256"]
        == sha256((HERE / "inputs.json").read_bytes()).hexdigest()
    )
    for name in ("m5", "validation", "generate"):
        assert replay["software"] == read(REPORT / f"{name}.json")["software"]
    assert (
        read(REPORT / "m5.json")["fastwan"]["video_sha256"]
        == prior["fastwan"]["video_sha256"]
    )
    previous = read(REPORT / "previous.json")
    assert previous["software"] == replay["software"]
    assert previous["native"]["runtime_sha256"] == replay["software"]["runtime_sha256"]
    assert previous["native"]["torch"] == "2.14.0"
    for row, (r, mode) in zip(
        previous["results"],
        ((i, m) for i in range(174, 204) for m in ("source", "dynamic")),
        strict=True,
    ):
        assert row["round"] == r and row["placement"] == mode
        assert row["calls"]["compiler/llvm_metal"] and 0 <= row["max_error"] < 3e-5
        assert row["mismatches"] == ([3455, 3456] if r == 202 else [])
        if r in (195, 196):
            assert row["calls"]["stream/native_wait"] >= 9
    tests = read(REPORT / "validation.json")
    assert (
        not tests["implicit_fallback"]
        and tests["compatibility_runtime"] == final["runtime"]
    )
    for key in ("tests", "wheel-tests"):
        assert tests["checks"][key].startswith("Ran 714 tests ")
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
                assert item["suite"] == ("U04" if r < 224 else "U03")
                assert item["topic"] == ref["topic"] and len(item["rows"]) == n
                assert item["counts"]["compiler/llvm_metal"] == calls
                if r < 224:
                    assert item["counts"]["cupy/resident_mixed"] == calls
                for row, control in zip(item["rows"], ref["rows"], strict=True):
                    assert row["shape"] == control["shape"]
                    errors = row["errors"]
                    assert errors and all(
                        0 <= v <= (1e-4 if r in (230, 231) and i == 0 else 3e-5)
                        for i, v in enumerate(errors)
                    )
                    worst = max(worst, *errors)
                    if r < 216 or r == 229:
                        assert errors[0] == 0
                    if 216 <= r < 224:
                        low, high = row["vote_range"]
                        assert high > low and row["winners"] == control["winners"]
                        assert len(row["winners"]) == row["shape"][0]
                        assert len(errors) == calls // 2 + 1
                    if r in (224, 225, 226):
                        assert len(errors) == 16 and not any(errors[3::4])
        print(f"| {r} | {ref['suite']} | {ref['topic']} | {n} | {worst:.3g} | Pass |")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    if len(sys.argv) > 1:
        save_runs(Path(sys.argv[1]))
    else:
        audit()
