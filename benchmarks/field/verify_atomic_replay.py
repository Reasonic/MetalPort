"""Check the M5 atomic, dynamic replay and erf reports without GPU dependencies."""

from collections import Counter
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "evidence/field/atomic-replay"
BUILDS = {"2.9.1", "2.14.0"}
TARGETS = {70, 72, 75, 80, 86, 87, 89, 90, 100, 101, 120}
OPS = {"and", "or", "xor", "add", "min", "max", "exch"}
PHASES = {
    "regular": (28601000, 1024),
    "large": (28702000, 512),
    "decode": (28803000, 512),
    "fresh": (31804000, 4096),
    "extended": (35102000, 8192),
    "isolated": (41273000, 4096),
}


def summarize(path):
    """Reduce one gradients.py JSONL file while retaining all failed inputs."""
    meta = json.loads(path.with_suffix(".meta.json").read_bytes())
    modes = Counter()
    dtypes = Counter()
    configs = sha256()
    failures = []
    raw = path.read_bytes()
    lines = raw.splitlines()
    assert len(lines) == meta["samples"]
    for i, line in enumerate(lines):
        row = json.loads(line)
        assert row["seed"] == meta["seed"] + i
        cfg = dict(row["config"])
        assert cfg.pop("erf_mode") == meta["erf_mode"]
        assert cfg.pop("precise_gaussian", False) == meta["precise_gaussian"]
        assert cfg["second"] and cfg["peak"]
        configs.update(json.dumps([row["seed"], cfg], sort_keys=True).encode())
        modes[cfg["mode"]] += 1
        dtypes[cfg["dtype"]] += 1
        if "failure" in row:
            failures.append(row)
        else:
            errors = row["errors"]
            assert {
                "out",
                "dq",
                "dk",
                "dv",
                "hvp_dq",
                "hvp_dk",
                "hvp_dv",
            } <= errors.keys()
            assert all(math.isfinite(x) and x >= 0 for x in errors.values())
    return dict(
        metadata=meta,
        modes=modes,
        types=dtypes,
        failures=failures,
        input_sha256=configs.hexdigest(),
        jsonl_sha256=sha256(raw).hexdigest(),
    )


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def dual(name):
    data = read(name)
    assert len(data) == 2 and {x["software"]["torch"] for x in data} == BUILDS
    for build in data:
        assert build["implicit_fallback"] is False
        yield build


def gaussian():
    seen = {}
    counts = Counter()
    for record in read("gaussian"):
        meta = record["metadata"]
        key = meta["software"]["torch"]
        assert key in BUILDS and meta["implicit_fallback"] is False
        assert (
            meta["gaussian"]
            and meta["second"]
            and meta["peak"]
            and meta["precise_scores"]
        )
        assert not any(
            meta[k]
            for k in (
                "native_scores",
                "compensated",
                "activations",
                "inverse",
                "extended",
                "wide",
            )
        )
        phase = next(
            name
            for name, value in PHASES.items()
            if value == (meta["seed"], meta["samples"])
        )
        assert meta["large"] is (phase == "large") and meta["decode"] is (
            phase == "decode"
        )
        assert meta.get("erf_only", False) is (phase == "isolated")
        n = meta["samples"]
        assert sum(record["types"].values()) == sum(record["modes"].values()) == n
        if phase == "isolated":
            assert record["modes"] == {"erf": n}
        else:
            assert record["modes"] == dict.fromkeys(
                ("erf", "gelu", "cdf_gate", "erfc"), n // 4
            )
        mode = meta["erf_mode"]
        ref = meta["precise_gaussian"]
        assert mode in ("precise", "torch_arm") and (not ref or phase == "regular")
        assert (key, phase, mode, ref) not in seen
        seen[key, phase, mode, ref] = record["input_sha256"]
        misses = record["failures"]
        assert len(misses) == meta["failed"] == len({row["seed"] for row in misses})
        assert all(
            row["config"]["mode"] == "erf"
            and row["failure"].startswith("AssertionError")
            for row in misses
        )
        if not ref and mode == "torch_arm":
            assert not misses
            counts["arm"] += n
        elif ref:
            assert len(misses) == (4 if mode == "torch_arm" else 0)
        else:
            counts["prior"] += n
            counts["misses"] += len(misses)
    for phase in PHASES:
        hashes = {seen[b, phase, "torch_arm", False] for b in BUILDS}
        if phase not in ("large", "decode"):
            hashes.update(seen[b, phase, "precise", False] for b in BUILDS)
        if phase == "regular":
            hashes.update(
                seen[b, phase, m, True]
                for b in BUILDS
                for m in ("precise", "torch_arm")
            )
        assert len(hashes) == 1
    assert len(seen) == 24 and counts == {"arm": 36864, "prior": 34816, "misses": 64}
    return counts


def replay(extended=False):
    wheel = {b["software"]["torch"]: b["software"] for b in dual("wheel")}
    tokens = {}
    steps = 96 if extended else 64
    models = set(json.loads(Path(__file__).with_name("routing-lock.json").read_bytes()))
    counts = Counter()
    for build in dual("boundary" if extended else "conditional"):
        if extended:
            assert build["software"] == wheel[build["software"]["torch"]]
            assert build["seed"] == 453937 and build["widths"] == [32, 2, 31, 17, 16]
        rows = build["rows"]
        assert len(rows) == 28 and {(r["model"], r["fuse"]) for r in rows} == {
            (model, fuse) for model in models for fuse in (False, True, "auto", "sdpa")
        }
        for r in rows:
            assert (
                r["replays"] == 10 and r["rejected"] == 5 and r["checked_indices"] > 0
            )
            if r["fuse"] == "sdpa":
                assert r["fusions"] == 2 and r["native"] == 0 and r["misses"] == 0
                counts["sdpa"] += 10
            elif r["fuse"] is True:
                assert r["model"] == "vit" or not r["misses"]
                counts["full_misses"] += r["misses"]
            else:
                assert r["max_abs_error"] == 0 and r["misses"] == 0
            counts["blocked"] += 5
    for impl in ("auto", "eager"):
        name = "prefix-" + impl
        if extended:
            name = "prefix-96" if impl == "auto" else "prefix-96-eager"
        for build in dual(name):
            assert build["impl"] == impl and build["steps"] == steps
            version = build["software"]["torch"]
            if extended:
                assert build["software"] == wheel[version]
            assert [m["model"] for m in build["runs"]] == ["pythia", "gpt"]
            for m in build["runs"]:
                assert m["impl"] == ("sdpa" if impl == "auto" else impl)
                assert m["replays"] == 8 * (steps + 1) and [
                    r["prompt"] for r in m["rows"]
                ] == list(range(8))
                for r in m["rows"]:
                    assert r["steps"] == r["exact"] == r["cache_choices"] == steps + 1
                    key = version, m["model"], r["prompt"]
                    assert (
                        tokens.setdefault(key, r["token_sha256"]) == r["token_sha256"]
                    )
                    assert math.isfinite(r["cache_relative_l2"])
                    if m["model"] == "pythia":
                        assert not r["cache_pass"]
                    probe = r["probe"]
                    assert probe["input_exact"] and probe["one_reproduces_cached"]
                    assert probe["one_error"] > 0 and probe["aligned_error"] == 0
                    assert r["cache_pass"] is (r["cache_relative_l2"] < 5e-5)
                    counts["prefix"] += r["exact"]
                    counts["different_history"] += bool(probe["changed_prior_layers"])
                    counts["cache_pass"] += r["cache_pass"]
    assert counts == dict(
        sdpa=140,
        full_misses=7 if extended else 5,
        blocked=280,
        prefix=6208 if extended else 4160,
        different_history=24,
        cache_pass=23 if extended else 29,
    )
    return counts


def atomics():
    totals = Counter()
    for build in dual("wide"):
        assert build["repeat"] == 512 and set(build["records"]) == {
            "or",
            "and",
            "xor",
            "add",
        }
        for row in build["records"].values():
            assert all(
                row[k] == 512
                for k in (
                    "cuda",
                    "shared",
                    "red",
                    "atom",
                    "cupy",
                    "wrapper0",
                    "wrapper1",
                )
            )
            assert row["rollback"] == 2560
            totals["wide"] += row["updates"]
            totals["wide_rollback"] += row["rollback"]
    expected = {
        f"{name}-{dtype}-{op}-{block}"
        for name, n in [("scatter", [6, 4, 1]), ("observe", [2, 1, 1])]
        for dtype, limit in zip(("i32", "i64", "fp32"), n, strict=True)
        for op in range(limit)
        for block in (32, 128, 512)
    }
    triton = set()
    for build in dual("scatter"):
        assert (
            len(build["rows"]) == 45 and {r["case"] for r in build["rows"]} == expected
        )
        for row in build["rows"]:
            c = row["counts"]
            assert (
                c["valid"] == build["repeat"] == 1024
                and c["invalid_order_or_scope"] == 2
            )
            seen = row["case"].startswith("observe")
            assert c["rollback"] == 1024 * (2 + int(seen))
            assert c.get("returned", 0) == (c["updates"] if seen else 0)
            assert row["ordered"] is row["case"].startswith("observe-i64")
            triton.add((row["case"], row["sha256"]))
            totals.update(c)
    assert len(triton) == 45
    images = set()
    for build in dual("images"):
        rows = build["rows"]
        assert len(rows) == 143 and {(r["arch"], r["op"], r["kind"]) for r in rows} == {
            (a, op, k)
            for a in TARGETS
            for op in OPS
            for k in ("atom", "red")
            if (op, k) != ("exch", "red")
        }
        for r in rows:
            images.add(tuple(r["sha256"][k] for k in ("ptx", "cubin", "fatbin")))
            assert set(r["counts"]) == {"cubin", "fatbin"}
            assert r["counts"]["cubin"] == r["counts"]["fatbin"]
            for c in r["counts"].values():
                assert c["valid"] == build["repeat"] == 256
                assert c.get("returned", 0) == (
                    c["updates"] if r["kind"] == "atom" else 0
                )
                assert c["updates"] == 36332 and c["rollback"] == 30
                totals.update({"machine_" + k: v for k, v in c.items()})
    assert len(images) == 143
    return totals


def packaged():
    binaries = {b["software"]["torch"]: b["software"] for b in dual("images")}
    wheel = set()
    totals = Counter()
    for build in dual("wheel"):
        version = build["software"]["torch"]
        assert build["software"] == binaries[version]
        wheel.add(build["wheel_sha256"])
        assert set(build["tests"]) == {"source", "installed"}
        for test in build["tests"].values():
            assert test["total"] == 1243 and test["skipped"] == (
                1 if version == "2.9.1" else 18
            )
            totals["passed"] += test["total"] - test["skipped"]
        assert build["prefix_exact"] == {"auto": 208, "eager": 208}
        assert build["wide"]["rollback"] == 1920
        assert (
            build["scatter"]["valid"] == 5760 and build["scatter"]["rollback"] == 13056
        )
        expected = {
            (
                r["seed"],
                "precise" if record["metadata"]["precise_gaussian"] else "torch_arm",
            )
            for record in read("gaussian")
            if record["metadata"]["software"]["torch"] == version
            for r in record["failures"]
        }
        controls = build["erf_controls"]
        assert len(controls) == len(expected) == 36
        assert {(r["seed"], r["matched"]) for r in controls} == expected
        assert all(math.isfinite(r["max_relative"]) for r in controls)
        prior = next(
            rec for rec in dual("conditional") if rec["software"]["torch"] == version
        )
        assert build["pooling"] == prior["rows"]
        totals["controls"] += len(controls)
        totals["prefix"] += sum(build["prefix_exact"].values())
    assert len(wheel) == 1
    return totals


def acceptance():
    comparison = read("before-after")
    software = {b["software"]["torch"]: b["software"] for b in dual("wheel")}
    hashes = {}
    for family in ("scatter", "images"):
        rows = read(family)[0]["rows"]
        inputs = [
            r["sha256"]["cubin"] if family == "images" else r["sha256"] for r in rows
        ]
        hashes[family] = sha256("".join(sorted(inputs)).encode()).hexdigest()
    results = {}
    for label, revision in (("entry", "5606d38"), ("installed", "dd958bf")):
        stage = comparison[label]
        assert stage["commit"].startswith(revision)
        builds = stage["builds"]
        assert len(builds) == 2 and {b["software"]["torch"] for b in builds} == BUILDS
        for b in builds:
            wheel = software[b["software"]["torch"]]
            if label == "installed":
                assert b["software"] == wheel
            else:
                assert b["software"]["runtime_sha256"] != wheel["runtime_sha256"]
                for k in ("python", "os", "os_version"):
                    assert b["software"][k] == wheel[k]
            for family, count in (("scatter", 45), ("images", 143)):
                assert b[family]["sha256"] == hashes[family]
                outcomes = b[family]["outcomes"]
                assert sum(outcomes.values()) == count and min(outcomes.values()) > 0
                assert outcomes.get("accepted", 0) == (
                    count if label == "installed" else 0
                )
                results[label, family] = outcomes.get("accepted", 0)
    return results


def regression():
    report = read("regression")
    software = {b["software"]["torch"]: b["software"] for b in dual("wheel")}
    assert set(map(int, report["inputs"])) == TARGETS
    rows = report["runs"]
    assert len(rows) == len(TARGETS) * len(BUILDS)
    assert {(r["arch"], r["software"]["torch"]) for r in rows} == {
        (a, b) for a in TARGETS for b in BUILDS
    }
    counts = dict(
        launches=3224,
        guards=3712,
        probe_launches=200,
        probe_guards=200,
        rejected_images=100,
        supplemental=0,
        controls=0,
    )
    for r in rows:
        assert r["software"] == software[r["software"]["torch"]]
        assert r["kernels"] == 400 and r["layouts"] == r["pairs"] == 2
        assert r["seed"] == 52340100 and 0 <= r["max_abs"] < 5e-5
        assert {k: r[k] for k in counts} == counts
    assert report["totals"] == {k: v * len(rows) for k, v in counts.items()}
    prior = json.loads((ROOT.parent / "architectures/ordered/audit.json").read_bytes())
    assert prior["inputs"] == report["inputs"]
    for row in rows:
        tag = {"2.9.1": "291", "2.14.0": "214"}[row["software"]["torch"]]
        path = ROOT / "regression" / f"{tag}-{row['arch']}.json.gz"
        with gzip.open(path, "rb") as stream:
            raw = stream.read(2**20)
        assert len(raw) < 2**20 and sha256(raw).hexdigest() == row["report_sha256"]
        source = json.loads(raw)
        assert source["implicit_fallback"] is False
        assert all(source[k] == row[k] for k in ("software", "arch", "seed", "pairs"))
        assert source["inputs"] == report["inputs"][str(row["arch"])]
        results = source["results"]
        assert len(results) == 800
        panels = {
            layout: {(r["panel"], r["id"]) for r in results if r["layout"] == layout}
            for layout in ("cubin", "native.fatbin")
        }
        assert (
            len(panels["cubin"]) == 400 and panels["cubin"] == panels["native.fatbin"]
        )
        assert all(0 <= r["max_abs"] < 5e-5 for r in results)
        assert max(r["max_abs"] for r in results) == row["max_abs"]
        for k in ("launches", "guards"):
            assert sum(r[k] for r in results) == row[k]
            assert (
                sum(r[k] + r["changed"][k] for r in source["probes"])
                == row["probe_" + k]
            )
        assert (
            sum(r["corrupt_rejected"] for r in source["probes"])
            == row["rejected_images"]
        )
    return report["totals"]


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    print("Gaussian", gaussian())
    print("Replay", replay())
    print("Boundary and 96-step replay", replay(True))
    print("Atomics", atomics())
    print("Packaged", packaged())
    print("Acceptance per build", acceptance())
    print("Regression", regression())


if __name__ == "__main__":
    main()
