"""Audit cache quality, prompt coverage, model identities and refresh accounting offline."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .verify_prefix import LAYERS, TRANSFORMERS

ROOT = Path(__file__).resolve().parents[2] / "evidence/field/causal-replay"
BASE = ROOT.parent / "atomic-replay"
LOCK = {}
for file in ("transfer-lock.json", "decode-lock.json"):
    LOCK.update(json.loads(Path(__file__).with_name(file).read_bytes()))
CORE = ("pythia", "gpt")
IMPL = ("auto", "eager")
LIMIT = 5e-5


def digest(value):
    assert re.fullmatch("[a-f0-9]{64}", value)
    return value


def archived():
    # The ordinary cached path must still reproduce the original failures.
    rows = {}
    for impl, file in zip(IMPL, ("prefix-96", "prefix-96-eager"), strict=True):
        for build in json.loads((BASE / (file + ".json")).read_bytes()):
            for run in build["runs"]:
                for r in run["rows"]:
                    key = build["software"]["torch"], impl, run["model"], r["prompt"]
                    assert key not in rows and r["steps"] == 97
                    rows[key] = r
    assert len(rows) == 64
    return rows


def bundled(folder):
    return [
        dict(data=json.loads(f.read_bytes()), sha256=sha256(f.read_bytes()).hexdigest())
        for f in sorted(folder.glob("*.json"))
    ]


def audit(reports, panel):
    if not __debug__:
        raise SystemExit("Enable assertions to audit benchmark coverage")
    capacity, steps, prompts = {
        "main": (128, 96, 8),
        "held": (208, 96, 4),
        "long": (288, 256, 2),
    }[panel]
    known = archived() if panel == "main" else {}
    models = tuple(LAYERS) if panel == "held" else CORE
    expected = {
        (v, impl, model)
        for v in TRANSFORMERS
        for impl in IMPL
        for model in models
        if (model, impl) != ("bloomz", "eager")
    }
    software = {}
    runtimes = set()
    seen = set()
    totals = Counter()
    prompts_seen = {}
    worst = 0.0
    for report in reports:
        data = report["data"]
        raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
        assert digest(report["sha256"]) == sha256(raw).hexdigest()
        version = data["software"]["torch"]
        assert software.setdefault(version, data["software"]) == data["software"]
        runtimes.add(digest(data["software"]["runtime_sha256"]))
        assert data["transformers"] == TRANSFORMERS[version]
        assert data["implicit_fallback"] is False and data["limit"] == LIMIT
        assert (data["capacity"], data["steps"]) == (capacity, steps)
        assert data["held_out"] is (panel == "held")
        assert data["baseline"] is (panel == "main")
        (run,) = data["runs"]
        model = run["model"]
        impl = data["impl"]
        key = version, impl, model
        assert key in expected and key not in seen
        seen.add(key)
        expected_impl = "eager" if model == "bloomz" or impl == "eager" else "sdpa"
        assert run["attention"] == expected_impl
        assert run["checkpoint"] == LOCK[model]["model"]
        assert run["revision"] == LOCK[model]["revision"]
        assert run["weights_sha256"] == LOCK[model]["weights_sha256"]
        assert math.isfinite(run["capture_s"]) and run["capture_s"] > 0
        plan = run["alignment"]
        assert plan["attention_sites"] == LAYERS[model]
        assert plan["projections"] > LAYERS[model]
        assert 0 <= plan["reduced_lengths"] <= capacity - 32
        widths = plan["refresh"]
        assert sorted(set(widths)) == widths and all(2 <= w <= capacity for w in widths)
        assert [r["prompt"] for r in run["rows"]] == list(range(prompts))
        for r in run["rows"]:
            n = r["length"]
            assert 0 < n <= capacity - steps and r["positions"] == steps + 1
            ref = digest(r["reference_sha256"])
            ids = n, digest(r["input_sha256"])
            assert prompts_seen.setdefault((model, r["prompt"]), ids) == ids
            a = r["aligned"]
            assert a["passed"] is True and 0 <= a["max_relative_l2"] < LIMIT
            assert a["choices"] == steps + 1 and a["token_sha256"] == ref
            assert 0 <= a["exact"] <= steps + 1 and 0 <= a["worst_step"] <= steps
            assert (a["exact"] == steps + 1) == (a["max_relative_l2"] == 0)
            worst = max(worst, a["max_relative_l2"])
            if known:
                prior = known[(*key, r["prompt"])]
                control = r["cached"]
                assert ref == control["token_sha256"] == prior["token_sha256"]
                assert control["exact"] == prior["cache_exact"]
                assert control["choices"] == prior["cache_choices"]
                assert control["max_relative_l2"] == prior["cache_relative_l2"]
                assert control["passed"] is prior["cache_pass"]
                totals["baseline_passed"] += int(control["passed"])
            else:
                assert "cached" not in r
            refresh = [w for w in widths if n < w <= n + steps]
            assert refresh == r["refresh"] and len(refresh) < steps
            counts = dict(full=steps, aligned=steps, incremental=steps - len(refresh))
            if refresh:
                counts["refresh"] = len(refresh)
            if known:
                counts["cached"] = steps
            times = r["times"]
            assert set(times) == set(counts)
            for k, v in times.items():
                assert v["count"] == counts[k]
                assert 0 < v["median_ms"] <= v["total_ms"] < math.inf
            assert math.isclose(
                times["aligned"]["total_ms"],
                times["incremental"]["total_ms"]
                + times.get("refresh", {}).get("total_ms", 0),
            )
            totals.update(
                runs=1,
                exact=a["exact"],
                choices=a["choices"],
                positions=steps + 1,
                refresh=len(refresh),
                incremental=steps - len(refresh),
            )
    assert len(runtimes) == 1 and seen == expected
    for model in models:
        assert len({prompts_seen[model, i] for i in range(prompts)}) == prompts
    assert totals["runs"] == prompts * len(expected)
    assert totals["positions"] == totals["choices"] == totals["runs"] * (1 + steps)
    assert totals["exact"] == totals["positions"]
    if known:
        assert totals["baseline_passed"] == 23 and totals["exact"] == 6208
    assert totals["refresh"] == {"main": 288, "held": 350, "long": 100}[panel]
    return dict(totals, max_relative_l2=worst, runtime=runtimes.pop())


def extra_reports(reports, runtime):
    seen = set()
    for report in reports:
        data = report["data"]
        raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
        assert digest(report["sha256"]) == sha256(raw).hexdigest()
        assert data["implicit_fallback"] is False
        version = data["software"]["torch"]
        assert data["transformers"] == TRANSFORMERS[version]
        assert data["software"]["runtime_sha256"] == runtime
        r = data["run"]
        model = r["model"]
        assert r["weights_sha256"] == LOCK[model]["weights_sha256"]
        key = version, r.get("seed", model)
        assert key not in seen
        seen.add(key)
        yield version, r


def audit_state(reports, runtime):
    # Number of channels per key or value after grouping the KV heads.
    channels = dict(
        gpt=768, neo=768, pythia=1024, small=192, smol=320, coder=128, bloomz=1024
    )
    coverage = set()
    inputs = {}
    totals = Counter()
    for version, r in extra_reports(reports, runtime):
        name = r["model"]
        coverage.add((version, name))
        assert inputs.setdefault(name, digest(r["input_sha256"])) == r["input_sha256"]
        assert r["layers"] == LAYERS[name] and r["capacity"] == 161
        assert r["attention"] == ("eager" if name == "bloomz" else "sdpa")
        assert r["elements"] == LAYERS[name] * channels[name] * 161 * 162
        assert (
            r["incremental"] > 0
            and r["refreshes"] >= 0
            and r["incremental"] + r["refreshes"] == 160
        )
        totals.update(
            prefixes=161,
            elements=r["elements"],
            incremental=r["incremental"],
            refresh=r["refreshes"],
        )
        for key in ("different_logits", "different_cache", "different_choices"):
            assert sorted(set(r[key])) == r[key] and all(1 <= n <= 161 for n in r[key])
            totals[key] += len(r[key])
    assert (
        totals["different_logits"]
        == totals["different_cache"]
        == totals["different_choices"]
        == 0
    )
    assert totals["prefixes"] == 2254 and totals["elements"] == 4279951872
    assert totals["incremental"] == 2123 and totals["refresh"] == 117
    assert coverage == {(v, m) for v in TRANSFORMERS for m in LAYERS}
    return dict(totals)


def audit_batches(reports, runtime, grouped=False, expanded=False):
    assert all(r["data"].get("preserve_batch", False) is grouped for r in reports)
    controls = json.loads(
        (ROOT.parent / "continuity/decode-controls.json").read_bytes()
    )["rows"]
    original = {
        r["seed"]: r for r in controls if not r["passed"] and r["dtype"] == "float32"
    }
    assert set(original) == {82158, 82168, 82230, 82235}
    seen = set()
    totals = Counter()
    for version, r in extra_reports(reports, runtime):
        seed = r["seed"]
        seen.add(seed)
        ctrl = original[seed]
        assert version == ctrl["torch"] and r["model"] == ctrl["name"]
        assert r["capacity"] == ctrl["capacity"] and r["steps"] == ctrl["steps"]
        assert r["replicated"] and len(r["trials"]) == ctrl["trials"]
        assert (
            max(t["ordinary"]["max_relative_l2"] for t in r["trials"])
            == ctrl["oracle_error"]
            >= LIMIT
        )
        assert ctrl["oracle_matched"] == ctrl["total"]
        steps = r["steps"]
        cases = 0
        for i, t in enumerate(r["trials"]):
            b = 1 + i % 3
            cases += b
            assert t["batch"] == b and t["trial"] == i
            assert t["prompt"] == (7 + 11 * i) % (r["capacity"] - steps - 2) + 2
            digest(t["input_sha256"])
            positions = b * (steps + 1)
            assert 0 <= t["equal_vectors"] <= positions
            totals.update(
                positions=positions, equal_vectors=t["equal_vectors"], trials=1
            )
            for key in ("ordinary", "aligned_batch", "single_batch", "aligned_single"):
                score = t[key]
                assert (
                    0 <= score["max_relative_l2"] < math.inf
                    and 0 <= score["worst_step"] <= steps
                )
                assert (
                    0 <= score["exact"] <= steps + 1
                    and 0 <= score["choices"] <= positions
                )
                assert (score["max_relative_l2"] == 0) == (score["exact"] == steps + 1)
                assert score["passed"] == (
                    score["max_relative_l2"] < LIMIT and score["choices"] == positions
                )
                digest(score["token_sha256"])
                totals[key] += int(score["passed"])
            assert t["ordinary"]["choices"] == positions
            assert t["aligned_batch"]["token_sha256"] == t["ordinary"]["token_sha256"]
            assert t["aligned_batch"]["choices"] == positions
            assert (
                t["aligned_batch"]["token_sha256"]
                == t["aligned_single"]["token_sha256"]
            )
        totals.update(incremental=r["incremental"], refresh=r["refreshes"])
        assert cases * (steps + 1) == ctrl["total"]
        assert (
            r["incremental"] > 0
            and r["refreshes"] >= 0
            and r["incremental"] + r["refreshes"] == cases * steps
        )
    assert (
        totals["trials"] == 24
        and totals["positions"] == 852
        and totals["ordinary"] == 18
    )
    if not expanded:
        assert totals["equal_vectors"] == (535 if grouped else 852)
        assert totals["aligned_single"] == 24
    assert totals["single_batch"] == 22
    assert totals["aligned_batch"] == (24 if grouped else 22)
    assert totals["refresh"] == (90 if expanded else 74 if grouped else 50)
    assert seen == set(original)
    return dict(totals)


def audit_expanded(reports, runtime):
    assert all(report["experiment"] == "expand_attention" for report in reports)
    totals = audit_grouped(reports, runtime, expanded=True)
    aligned = [
        trial["aligned_batch"]
        for report in reports
        for trial in report["data"]["run"]["trials"]
    ]
    totals["zero_batch_error"] = sum(r["max_relative_l2"] == 0 for r in aligned)
    assert totals["zero_batch_error"] == 24 and totals["equal_vectors"] == 458
    assert totals["aligned_single"] == 22
    return totals


def audit_grouped(reports, runtime, expanded=False):
    previous = json.loads((ROOT / "batches.json").read_bytes())
    trials = {r["data"]["run"]["seed"]: r["data"]["run"]["trials"] for r in previous}
    totals = audit_batches(reports, runtime, grouped=True, expanded=expanded)
    for item in reports:
        run = item["data"]["run"]
        for old, new in zip(trials[run["seed"]], run["trials"], strict=True):
            for key in (
                "trial",
                "input_sha256",
                "batch",
                "prompt",
                "ordinary",
                "single_batch",
            ):
                assert new[key] == old[key]
    return totals


def audit_latency(reports, runtime):
    # The only intended change relative to the main panel is the run length.
    matched = {}
    for report in json.loads((ROOT / "main.json").read_bytes()):
        data = report["data"]
        if data["impl"] == "auto":
            model = data["runs"][0]["model"]
            matched[data["software"]["torch"], model] = data
    result = {}
    for report in reports:
        data = report["data"]
        raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
        assert digest(report["sha256"]) == sha256(raw).hexdigest()
        assert data["software"]["runtime_sha256"] == runtime
        (run,) = data["runs"]
        key = data["software"]["torch"], run["model"]
        assert key not in result
        expected = matched[key]
        assert {k: v for k, v in data.items() if k != "runs"} == {
            k: v for k, v in expected.items() if k != "runs"
        }
        old = expected["runs"][0]
        assert run["capture_s"] > 0 and math.isfinite(run["capture_s"])
        assert {k: v for k, v in run.items() if k not in ("rows", "capture_s")} == {
            k: v for k, v in old.items() if k not in ("rows", "capture_s")
        }
        assert len(run["rows"]) == 3
        for row, ref in zip(run["rows"], old["rows"][:3], strict=True):
            assert {k: v for k, v in row.items() if k != "times"} == {
                k: v for k, v in ref.items() if k != "times"
            }
            assert row["times"].keys() == ref["times"].keys()
            for k, stats in row["times"].items():
                assert stats["count"] == ref["times"][k]["count"]
                assert 0 < stats["median_ms"] <= stats["total_ms"] < math.inf
            t = row["times"]
            assert math.isclose(
                t["aligned"]["total_ms"],
                t["incremental"]["total_ms"] + t.get("refresh", {}).get("total_ms", 0),
            )
        warm = run["rows"][1:]
        result[key] = {
            k: round(sum(row["times"][k]["total_ms"] for row in warm) / 192, 3)
            for k in ("cached", "aligned", "full")
        }
    assert result.keys() == matched.keys()
    return result


def check_package():
    info = json.loads((ROOT / "package.json").read_bytes())
    runtime = info["wheels"]["final"]
    digest(runtime["wheel_sha256"])
    assert runtime["files"] == 230
    tests = info["tests"]
    assert set(tests) == set(TRANSFORMERS)
    for version, row in tests.items():
        digest(row["log_sha256"])
        assert row["total"] == 1252 and row["skipped"] == (
            1 if version == "2.9.1" else 18
        )
    return digest(runtime["runtime_sha256"])


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    runtime = check_package()
    for name in ("main", "held", "long"):
        counts = audit(json.loads((ROOT / (name + ".json")).read_bytes()), name)
        assert counts.pop("runtime") == runtime
        print(name, counts)
    for name, auditor in [
        ("batches", audit_batches),
        ("grouped", audit_grouped),
        ("expanded", audit_expanded),
        ("state", audit_state),
        ("latency", audit_latency),
    ]:
        counts = auditor(json.loads((ROOT / (name + ".json")).read_bytes()), runtime)
        print(name, counts)


if __name__ == "__main__":
    main()
