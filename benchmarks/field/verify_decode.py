"""Build a compact, auditable ledger for cache replay and learned attention."""

import argparse
import json
import shlex
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1] / "evidence/field/decode.json"
SEEN = "small smol coder neo pythia gpt".split()
FRESH = "code bloomz swallow q2 q3 med".split()
OTHER = [n for n in FRESH if n != "bloomz"]
# Each entry fixes the inputs before checking the results.
PANELS = {
    "fresh": (FRESH, 8, 32, 128, "scores", "bfloat16"),
    "seen": (SEEN, 8, 32, 128, "scores", "float32"),
    "large": (["small", "coder", "pythia"], 6, 16, 1024, "ordered", "float32"),
    "large2": (["med", "q3", "swallow"], 6, 16, 1024, "ordered", "float32"),
    "mixed": (["small", "smol", "coder", "gpt"], 6, 16, 128, "scores", "float16"),
    "fresh32": (OTHER, 6, 16, 128, "scores", "float32"),
    "sdpa": (SEEN, 12, 24, 128, "full", "float32"),
    "native": (SEEN, 12, 24, 128, "ordered", "float32"),
    "full": (OTHER, 6, 16, 128, "full", "float32"),
    "freshB": (["bloomz"], 6, 16, 128, "full", "float32"),
    "core": (SEEN, 8, 12, 128, "scores", "float32"),
    "new": (OTHER, 8, 12, 128, "scores", "float32"),
    "alibi": (["bloomz"], 8, 12, 128, "ordered", "float32"),
}
ORACLE = ("core", "new", "alibi")
SDPA = ("full", "sdpa", "native")
SEEDS = {
    "large": 83154,
    "large2": 82952,
    "mixed": 19854,
    "fresh32": 89523,
    "full": 45349,
    "freshB": 74336,
}


def commands(out, tag, alt):
    """Print reproducible shell commands for one installed PyTorch build."""

    def issue(mod, name, *args):
        print(
            shlex.join(
                [
                    "python",
                    "-m",
                    "benchmarks.field." + mod,
                    str(out / (name + ".json")),
                    *map(str, args),
                ]
            )
        )

    print("export PYTORCH_ENABLE_MPS_FALLBACK=0")
    print(shlex.join(["mkdir", "-p", str(out)]))
    for key, (models, trials, steps, cap, mode, dtype) in PANELS.items():
        opts = [
            "--dtype",
            dtype,
            "--steps",
            steps,
            "--capacity",
            cap,
            "--seed",
            SEEDS.get(key, 41564),
        ]
        opts.extend(["--prompts"] if trials == 8 else ["--trials", trials])
        opts.extend(["--impl", "sdpa"] if key in SDPA else ["--weights"])
        if key in ORACLE:
            opts.append("--oracle")
        if mode != "full":
            opts.append("--" + mode)
        issue("cache_decode", tag + key + alt, *models, *opts, "--fetch")
    issue("cache_reference", tag + "ref" + alt, "pythia", "neo", "coder", "small")
    for key, count, seed in (("learn", 12, 7313), ("hold", 16, 20339)):
        issue(
            "score_training",
            tag + key + alt,
            "--repeat",
            count,
            "--seed",
            seed,
            "--fetch",
        )
    for mod, label in (("visible", "vis"), ("routed", "route")):
        issue(mod, tag + alt + label, "--fetch")
    for label, rev in (("old", 1), ("new", 1), ("new", 2), ("old", 2)):
        print(
            "# Select the baseline package"
            if label == "old"
            else "# Select the candidate package"
        )
        issue(
            "cache_commit",
            f"commit{tag.removeprefix('v')}{alt}{label}{rev}",
            *(["--reverse"] if rev == 2 else []),
        )


def reference(data):
    results = []
    for r in data["rows"]:
        samples = r["runs"]
        assert len(samples) == 104
        results.append(
            dict(
                name=r["name"],
                matched=sum(len(set(x["choices"])) == 1 for x in samples),
                errors=[max(x["errors"][i] for x in samples) for i in range(5)],
            )
        )
    return dict(comparisons=data["comparisons"], rows=results)


def read(path):
    return json.loads(path.read_bytes())


def decode(data):
    assert data["implicit_fallback"] is False
    details = []
    for r in data["rows"]:
        runs = r["runs"]
        total = sum(run["total"] for run in runs)
        assert sum(run["batch"] for run in runs) * (data["steps"] + 1) == total
        assert r["replays"] == len(runs) * (data["steps"] + 1)
        assert r["calls"] == r["sites"] * r["replays"]
        assert r["index_checks_valid"] <= r["replays"] * r["checked_sites"]
        summaries = dict(
            name=r["name"],
            passed=r["passed"],
            replays=r["replays"],
            matched=sum(run["matched"] for run in runs),
            predictions=total,
            exact=sum(run["exact"] for run in runs),
            max_errors=[max(run["errors"][i] for run in runs) for i in range(3)],
            partial=r["partial_commits"],
            slices=r["slice_updates"],
            rejected=r["rejected"],
            calls=r["calls"],
            limit=r["limit"],
            checks=r["index_checks_valid"],
            peak_cache_bytes=max(run["bytes_per_cache"] for run in runs),
        )
        if data["oracle"]:
            summaries.update(
                oracle_matched=sum(run["oracle_matched"] for run in runs),
                oracle_error=max(run["oracle_error"] for run in runs),
            )
        if not r["passed"]:
            summaries["reason"] = r["detail"]
        details.append(summaries)
    return dict(
        mode="ordered" if data["ordered"] else "scores" if data["scores"] else "full",
        dtype=data["dtype"],
        impl=data["impl"],
        seed=data["seed"],
        steps=data["steps"],
        capacity=data["capacity"],
        weights=data["weights"],
        prompts=data["prompts"],
        oracle=data["oracle"],
        rows=details,
    )


def training(data):
    rows = []
    for r in data["rows"]:
        assert r["passed"]
        runs = r["runs"]
        assert len(runs) == data["repeat"] * (48 if r["name"] == "swinb" else 5)
        assert all(len(x["errors"]) == 6 for x in runs)
        rows.append(
            dict(
                name=r["name"],
                cases=len(runs),
                layers=len({x["layer"] for x in runs}),
                worst_relative=[max(x["errors"][i][0] for x in runs) for i in range(6)],
                worst_absolute=[max(x["errors"][i][1] for x in runs) for i in range(6)],
            )
        )
    return dict(
        seed=data["seed"], repeat=data["repeat"], order=data["order"], rows=rows
    )


def updates(data):
    assert data["steps"] == 64
    rows = []
    for r in data["rows"]:
        assert r["replays"] == 70 and r["rejected"] == 2
        assert all(
            len(times) == 64 and median(times) == r["median_ms"][key]
            for key, times in r["samples_ms"].items()
        )
        rows.append({k: v for k, v in r.items() if k != "samples_ms"})
    if data["reverse"]:
        rows.reverse()
    return rows


def collect(path, tag):
    out = []
    for alt in ("", "alt"):
        ref = read(path / f"{tag}fresh{alt}.json")
        software = ref["software"]

        def load(name, old=False):
            d = read(path / f"{name}.json")
            if not old:
                assert d["software"] == software, name
            assert d["software"]["torch"] == software["torch"]
            return d

        row = dict(software=software, transformers=ref["transformers"])
        row["eager_reference"] = reference(load(f"{tag}ref{alt}"))
        row["decode"] = {key: decode(load(f"{tag}{key}{alt}")) for key in PANELS}
        row["training"] = {
            key: training(load(f"{tag}{key}{alt}")) for key in ("learn", "hold")
        }
        row["regression"] = {}
        for key in ("vis", "route"):
            data = load(f"{tag}{alt}{key}")
            assert not data["implicit_fallback"] and all(
                r["passed"] for r in data["rows"]
            )
            row["regression"][key] = len(data["rows"])
        results = {}
        for variant in ("old", "new"):
            for order in (1, 2):
                name = f"commit{tag.removeprefix('v')}{alt}{variant}{order}"
                data = load(name, variant == "old")
                assert data["reverse"] == (order == 2)
                if variant == "old":
                    assert (
                        row.setdefault(
                            "baseline_runtime", data["software"]["runtime_sha256"]
                        )
                        == data["software"]["runtime_sha256"]
                    )
                results[f"{variant}{order}"] = updates(data)
        row["cache"] = results
        out.append(row)
    return out


def audit(rows):
    assert len(rows) == 2 and len({r["software"]["torch"] for r in rows}) == 2
    assert len({r["software"]["runtime_sha256"] for r in rows}) == 1
    assert set(read(HERE / "decode-lock.json")) == set(FRESH)
    for build in rows:
        assert build["baseline_runtime"] != build["software"]["runtime_sha256"]
        assert build["regression"] == dict(vis=50, route=50)
        controls = build["eager_reference"]["rows"]
        assert {r["name"] for r in controls} == {"small", "neo", "pythia", "coder"}
        for row in controls:
            assert 0 <= row["matched"] <= 104 and len(row["errors"]) == 5
        for entry in build["training"].values():
            assert {r["name"] for r in entry["rows"]} == set(
                read(HERE / "score-lock.json")
            )
            assert all(max(r["worst_relative"]) < 5e-4 for r in entry["rows"])
        pairs = build["cache"]
        assert set(pairs) == {"old1", "old2", "new1", "new2"}
        for i in range(8):
            for key, result in pairs.items():
                assert len(result) == 8
                r = result[i]
                assert r["derived"] == (i % 2 == 1)
                assert r["bytes"] == [3, 48, 128, 192][i // 2] * 1024**2
                assert r["checks"] == (2 * r["layers"] if key.startswith("old") else 1)
                assert r["partial"] == (64 if i >= 2 and key.startswith("new") else 0)
                assert r["median_ms"]["replay"] > 0
        assert set(build["decode"]) == set(PANELS)
        for key, (models, trials, steps, cap, mode, dtype) in PANELS.items():
            data = build["decode"][key]
            assert (data["steps"], data["capacity"], data["mode"], data["dtype"]) == (
                steps,
                cap,
                mode,
                dtype,
            )
            assert data["oracle"] == (key in ORACLE)
            assert data["prompts"] == (trials == 8)
            assert data["weights"] == (key not in SDPA)
            assert data["impl"] == ("sdpa" if key in SDPA else "eager")
            assert data["seed"] == SEEDS.get(key, 41564)
            assert [r["name"] for r in data["rows"]] == models
            for r in data["rows"]:
                assert r["replays"] == trials * (steps + 1) and r["rejected"] == 3
                assert r["predictions"] == r["replays"] * (1 if trials == 8 else 2)
                assert (r["calls"] > 0) == (mode != "ordered")
                if mode != "full":
                    assert r["exact"] == r["replays"] and max(r["max_errors"]) == 0
                    assert r["matched"] == r["predictions"]
                if cap == 1024:
                    assert r["partial"] > 0
                passed = (
                    r["matched"] == r["predictions"]
                    and max(r["max_errors"]) < r["limit"]
                )
                if data["oracle"]:
                    passed = (
                        passed
                        and r["oracle_matched"] == r["predictions"]
                        and r["oracle_error"] < r["limit"]
                    )
                assert r["passed"] == passed
    print(
        "Verified both builds. The full-fusion and uncached diagnostics retain failures."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combine", type=Path)
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--alternate", action="store_true")
    parser.add_argument("--tag", default="v6")
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    assert __debug__
    if args.commands:
        commands(args.commands, args.tag, "alt" if args.alternate else "")
        raise SystemExit
    data = collect(args.combine, args.tag) if args.combine else read(args.report)
    audit(data)
    if args.combine:
        args.report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
