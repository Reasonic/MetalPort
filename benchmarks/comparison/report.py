"""Check the comparison records and export timings, excluding logs and model data."""

import hashlib
import json
from pathlib import Path
from statistics import median, mean
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "outputs/v022"
MODES = ("native", "metalport", "mpsify", "TorchDevice")
NAMES = ("rwkv", "ladder", "ssn", "nat", "pythia", "smollm")


def read(file):
    return json.loads((DATA / file).read_bytes())


def main():
    compat = read("compatibility.json")
    results = json.loads((ROOT / "evidence/transfer/results.json").read_bytes())
    suites = {key: value["passes"] for key, value in compat["suites"].items()}
    assert suites == results["conformance"] and sum(suites.values()) == 400
    assert not compat["implicit_fallback"]
    assert re.search(r"Ran 563 tests in .*?s\s+OK\n", (DATA / "tests.log").read_text())
    runtime = compat["runtime"]
    fixtures = {**results["after"], **results["extra"]}
    assert all(r["runtime"] == runtime and r["completed"] for r in fixtures.values())
    data = dict(
        version="0.22.0",
        device="M5 10-core GPU, 32 GB",
        torch=compat["torch"],
        implicit_fallback=False,
        runtime=runtime,
        compiler_cases=suites,
        seed=compat["seed"],
        wheel_tests=563,
        scripts={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob("*.py"))
        },
    )
    data["support"] = [
        read(f"compare/support-{n}-{mode}.json") for n in NAMES for mode in MODES[2:]
    ]
    for r in data["support"]:
        if not r["completed"]:
            assert r["stage"] == "load"
            r["reason"] = r["reason"].partition(" Please refer")[0]
    data["language"] = {}
    for name in ("pythia", "smollm"):
        table = data["language"][name] = {}
        ref = read(f"compare/1-{name}-native.json")
        for mode in (*MODES, "compiled"):
            runs = [read(f"compare/{trial}-{name}-{mode}.json") for trial in (1, 2, 3)]
            for r in runs:
                assert r["top1"] == ref["top1"] and r["shape"] == ref["shape"]
                assert r["n"] == len(ref["top1"]) and len(r["ms"]) == 21
                assert r["median_ms"] == median(r["ms"]) and min(r["ms"]) > 0
                if mode != "compiled":
                    assert r["sha256"] == ref["sha256"]
            assert len(set(r["sha256"] for r in runs)) == 1
            table[mode] = dict(
                positions=ref["n"],
                identical_top1=True,
                sha256=runs[0]["sha256"],
                ms=[r["ms"] for r in runs],
                median_ms=median(r["median_ms"] for r in runs),
            )
        print(name, {m: round(r["median_ms"], 3) for m, r in table.items()})
    data["detection"] = {}
    ref = read("yolo-a-native.json")
    data["inputs"] = ref["inputs"]
    data["image_shapes"] = ref["passes"][0]["shapes"]
    for mode in MODES:
        runs = [read(f"yolo-{t}-{mode}.json") for t in "abc"]
        for r in runs:
            assert r["inputs"] == ref["inputs"] and len(r["passes"]) == 2
            for row in r["passes"]:
                assert row["sha256"] == ref["passes"][0]["sha256"]
                assert row["shapes"] == data["image_shapes"]
                assert (
                    len(row["ms"]) == 128
                    and min(row["ms"]) > 0
                    and mean(row["ms"]) == row["mean_ms"]
                )
        tab = data["detection"][mode] = {"sha256": ref["passes"][0]["sha256"]}
        for i, key in enumerate(("first", "repeat")):
            times = [r["passes"][i]["ms"] for r in runs]
            tab[key] = dict(ms=times, median_mean_ms=median(map(mean, times)))
        print(mode, [round(tab[k]["median_mean_ms"], 3) for k in ("first", "repeat")])
    target = ROOT / "evidence/transfer/comparison.json"
    target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
