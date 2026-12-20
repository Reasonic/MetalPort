"""Check cached agreement and the separate uncached-reference panel offline."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

LAYERS = {
    "bloomz": 24,
    "pythia": 24,
    "small": 30,
    "coder": 24,
    "smol": 32,
    "gpt": 6,
    "neo": 12,
}
MODELS = set(LAYERS)
TRANSFORMERS = {"2.9.1": "4.57.3", "2.14.0": "5.25.1"}
BUILDS = set(TRANSFORMERS)
ROOT = Path(__file__).resolve().parents[2] / "evidence/field/attention-replay"


def compact(paths):
    reports = []
    for path in sorted(paths):
        data = path.read_bytes()
        report = json.loads(data)
        report["source_sha256"] = sha256(data).hexdigest()
        for row in report["rows"]:
            for run in row["runs"]:
                for k in ("eager_ms", "replay_ms"):
                    assert len(run.pop(k)) == report["steps"] + 1
        reports.append(report)
    return reports


def audit(reports, controls=False, batched=False):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    seen = set()
    prompts = {}
    comparisons = {}
    builds = {}
    runtimes = set()
    totals = Counter()
    misses = []
    for report in reports:
        software = report["software"]
        version = software["torch"]
        assert version in BUILDS and report["transformers"] == TRANSFORMERS[version]
        runtimes.add(software["runtime_sha256"])
        assert builds.setdefault(version, software) == software
        ordered = report["ordered"]
        assert report["auto"] is (not ordered)
        assert report["journal"] and report["live"]
        assert report["prompts"] is (not batched)
        assert report["seed"] == (37034057 if batched else 30231057)
        assert report["dtype"] == "float32"
        assert report["implicit_fallback"] is False
        assert not report["scores"] and not report["weights"]
        oracle = report["oracle"]
        if batched:
            assert not oracle and report["impl"] == "auto"
            cap, steps = 47, 16
        elif controls:
            assert oracle and report["impl"] in ("eager", "auto")
            cap, steps = 128, 32 if report["impl"] == "eager" else 64
        else:
            assert report["impl"] == "auto"
            cap, steps = (128, 32) if oracle else (640, 512)
        assert (report["capacity"], report["steps"]) == (cap, steps)
        width = report["key_bucket"]
        assert 1 <= width <= cap and report["rows"]
        for row in report["rows"]:
            name = row["name"]
            key = version, name, steps, width, "ordered" if ordered else "auto"
            assert key not in seen
            seen.add(key)
            runs = row["runs"]
            assert len(runs) == (5 if batched else 8) and row["rejected"] == 3
            assert row["limit"] == 5e-5 and row["sampled_driver_bytes"] > 0
            assert row["replays"] == len(runs) * (steps + 1)
            sites = row["sites"]
            assert row["calls"] == row["replays"] * sites
            eager = name == "bloomz" or report["impl"] == "eager"
            assert row["impl"] == ("eager" if eager else "sdpa")
            assert sites == (LAYERS[name] if eager and not ordered else 0)
            if not ordered:
                assert row["native_sdpa_sites"] == (0 if eager else LAYERS[name])
            lens = [r["prompt"] for r in runs]
            assert all(0 < n < cap - steps for n in lens)
            assert prompts.setdefault(name, lens) == lens
            if batched:
                assert lens == [9, 20, 2, 13, 24]
                assert [r["batch"] for r in runs] == [1, 2, 3, 1, 2]
            expected = {
                min(cap, math.ceil((length + j) / width) * width)
                for length in lens
                for j in range(1, steps + 1)
            }
            assert row["decode_widths"] == sorted(expected)
            passed = True
            for r in runs:
                n = steps + 1
                assert batched or r["batch"] == 1
                assert r["total"] == r["matched"] == n * r["batch"]
                assert r["exact"] == n
                assert r["errors"] == [0, 0, 0]
                totals[f"exact_{steps}"] += n
                totals["choices"] += r["total"]
                if oracle:
                    assert r["oracle_matched"] == r["eager_oracle_matched"] == n
                    error = r["oracle_error"]
                    assert error == r["eager_oracle_error"] and 0 <= error < math.inf
                    passed &= error < row["limit"]
            assert row["passed"] == passed
            if oracle:
                errors = [r["oracle_error"] for r in runs]
                assert comparisons.setdefault((version, name, steps), errors) == errors
            if not passed:
                assert row["detail"] == "Uncached comparison failed"
                misses.append((*key, max(r["oracle_error"] for r in runs)))
            totals["rejections"] += row["rejected"]
    if batched:
        models = MODELS - {"neo"}
        configs = [(16, 13, "auto")]
    elif controls:
        models = {"pythia", "gpt"}
        panels = [(32, "auto"), (32, "ordered"), (64, "auto")]
        configs = [(s, w, mode) for s, mode in panels for w in (64, 1)]
    else:
        models = MODELS
        configs = [(512, 64, "auto"), (32, 64, "auto"), (32, 1, "auto")]
    assert seen == {
        (v, m, s, w, mode) for v in BUILDS for m in models for s, w, mode in configs
    }
    assert len(runtimes) == 1
    return dict(
        **totals,
        paired_prompts=sum(map(len, comparisons.values())),
        uncached_misses=sorted(misses),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", type=Path)
    parser.add_argument("--save", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--batched", action="store_true", help="Check variable batch sizes"
    )
    group.add_argument(
        "--controls",
        action="store_true",
        help="Check the paired Pythia and GPT diagnostics",
    )
    args = parser.parse_args()
    filename = (
        "batched.json"
        if args.batched
        else "controls.json"
        if args.controls
        else "prefix.json"
    )
    rows = (
        compact(args.reports)
        if args.reports
        else json.loads((ROOT / filename).read_bytes())
    )
    print(
        json.dumps(audit(rows, controls=args.controls, batched=args.batched), indent=2)
    )
    if args.save:
        args.save.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
