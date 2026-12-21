"""Recompute the local compatibility report from saved inputs and outcomes."""

import base64
from hashlib import sha256
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2] / "evidence/field/local30"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def snapshot(obj):
    import math

    size = math.prod(obj["shape"])
    width = {"torch.float32": 4, "torch.float64": 8, "<f4": 4}[obj["dtype"]]
    assert len(base64.b64decode(obj["bytes"], validate=True)) == size * width


def check():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    manifest = load("manifest")
    first = load("first-wheel")
    assert manifest["source_commit"].startswith("c082421")
    assert manifest["binary_manifest"] == first["binary_manifest"]
    images = {
        item["stem"] + "." + suffix: info["sha256"]
        for item in manifest["binary_manifest"]
        for suffix, info in item["files"].items()
    }
    assert len(images) == 18
    abi = load("abi")
    assert not abi["linked"]["relocations"]
    assert sum(map(len, abi["relocatable"]["relocations"].values())) == 11
    for entry in abi.values():
        for name in ("first", "second"):
            assert sorted(entry["entries"][name]) == [[0, 0, 8], [1, 8, 4], [2, 16, 8]]
        assert entry["loader_error"] == "Unexpected CUDA 12.6 ELF layout"
    weights = {}
    for lock in ("transfer-lock.json", "decode-lock.json"):
        weights.update(json.loads(Path(__file__).with_name(lock).read_text()))
    for model in ("neo", "smol", "coder", "qwen3", "q3"):
        result = load("guard-" + model)
        assert result["software"]["runtime_sha256"] == manifest["runtime_sha256"]
        assert (
            result["software"]["torch"] == "2.14.0" and not result["implicit_fallback"]
        )
        assert (
            result["model"] == model
            and result["weights"] == weights[model]["weights_sha256"]
        )
        serial, group = result["rows"]
        assert not serial["requested_grouping"] and not serial["grouped"]
        expected = model in ("neo", "smol", "coder")
        assert group["requested_grouping"] and group["grouped"] == expected
        if expected:
            assert group["fallback"] is None
        else:
            assert group["fallback"] == "per-head normalization"
            control = load("wheel-" + model)
            assert control["software"]["runtime_sha256"] == first["runtime_sha256"]
            assert control["weights"] == result["weights"]
            baseline, rejected = control["rows"]
            assert baseline["passed"] and baseline["exact"] == 48
            assert (
                rejected["grouped"]
                and not rejected["passed"]
                and rejected["exact"] == 0
            )
            assert len(rejected["caches"]) == 12 and all(
                c["bad"] for c in rejected["caches"]
            )
        for row, calls in zip((serial, group), (48, 12 if expected else 48)):
            assert (
                row["exact"] == row["positions"] == 48
                and row["calls"] == calls
                and row["passed"]
            )
            assert 48 / statistics.median(row["times"]) == row["throughput"]
            assert len(row["caches"]) == 12
            for kv in row["caches"]:
                assert not kv["bad"] and kv["state_sha256"] == kv["reference_sha256"]
        print(
            model,
            round(group["throughput"] / serial["throughput"], 3)
            if expected
            else "serial fallback",
        )
    engine = load("engine")
    assert (
        sha256(base64.b64decode(engine["model_base64"])).hexdigest() == engine["sha256"]
    )
    for case, key in zip(engine["cases"], ("min", "opt", "max"), strict=True):
        assert (
            case["inputs"]["features"]["shape"] == engine["profiles"]["features"][key]
        )
        snapshot(case["inputs"]["features"])
        snapshot(case["outputs"]["scores"])
    for build, choices in (("291", 1095), ("214", 375)):
        tests = manifest["tests"][build]
        assert tests["total"] == 1299
        assert (
            len(tests["skip_reasons"])
            == tests["skipped"]
            == (6 if build == "291" else 18)
        )

        def read(part):
            return load(build + "-" + part)

        vision = [
            r
            for report in read("conditional")
            for r in report["rows"]
            if r["fuse"] is True
        ]
        assert (
            len(vision) == 14
            and sum(r["replays"] for r in vision) == 140
            and not any(r["misses"] for r in vision)
        )
        assert all(
            r["fusions"] >= 2 and not r["native"] and r["fused_calls"] for r in vision
        )
        assert all(r["bounded_products"] == 180 for r in vision if r["model"] == "vit")
        gen = read("generation")
        for key, h in gen.items():
            (row,) = h["rows"]
            trials = row["runs"]
            matches = sum(t["matched"] for t in trials)
            assert len(trials) == 8 and sum(t["total"] for t in trials) == choices
            if key == "old":
                assert matches == choices - 1
            if h["auto"] or (build == "291" and key in ("free", "safe")):
                assert (
                    row["passed"]
                    and matches == choices
                    and all(not any(t["errors"]) for t in trials)
                )
            if build == "214" and key == "free":
                assert matches == 371 and not row["passed"]
            if build == "214" and key == "held":
                assert (
                    not row["passed"]
                    and sum(t["errors"][0] > 5e-5 for t in trials) == 5
                )
        precision = read("precision")
        pythia = precision["pythia-float32"]["trials"]
        assert (
            sum(x["matches"] for x in pythia) == 512
            and sum(x["passed"] for x in pythia) == 6
        )
        for label, passes in [("float16", 1 if build == "291" else 2), ("bfloat16", 0)]:
            trials = [
                t
                for k, d in precision.items()
                if k.endswith("-" + label)
                for t in d["trials"]
            ]
            assert len(trials) == 8 and sum(t["passed"] for t in trials) == passes
            assert sum(bool(t.get("eager_nonfinite")) for t in trials) == int(
                build == "291" and label == "float16"
            )
        probes = read("trace")
        assert len(probes) == 9 and all(
            not trial["ops"][-1]["exact"]
            for item in probes.values()
            for trial in item["rows"]
        )
        replay = read("windows")
        for name in ("projection", "ring-smol"):
            windows = replay[name]["windows"]
            assert sum(r["steps"] for r in windows) == 34 and all(
                r["exact"] for r in windows
            )
        for name in ("unequal-neo", "unequal-smol"):
            report = replay[name]["report"]
            assert (
                report["paired_calls"] == report["steps"] == len(report["checks"]) == 8
            )
            assert all(
                not r["bad"] and r["state_sha256"] == r["reference_sha256"]
                for r in report["checks"]
            )
        r = read("returns")
        sites = [(x["panel"], x["id"], s) for x in r["rows"] for s in x["sites"]]
        assert len(sites) == 147 and sum(len(x["errors"]) for x in r["rows"]) == 368
        assert [(p, i, s["continuation"]) for p, i, s in sites if any(s["taken"])] == [
            ("reserve", 87, 1856)
        ]
        kernel = read("kernels")
        assert {row["name"]: row["sha256"] for row in kernel["bits"]["rows"]} == images
        assert (
            len(kernel["bits"]["rows"]) == 18
            and sum(r["launches"] for r in kernel["bits"]["rows"]) == 108
        )
        assert sum(r["launches"] for r in kernel["tiles"]["rows"]) == 93
        assert all(
            row["valid"] == 2 and row["cache_hits"] == 3
            for row in kernel["tune"]["rows"]
        )
        assert (
            kernel["client"]["checks"]
            == kernel["client"]["builds"]
            == kernel["client"]["counts"]["compiler/llvm_metal"]
            == 8
        )
        sort = kernel["upsort"]
        assert sum(x["passes"] for x in sort["rows"].values()) == sort["counts"][
            "compiler/llvm_metal"
        ] == 96 and all(not x["misses"] for x in sort["rows"].values())
        ranks = read("ranks")
        assert len(ranks["ranks"]) == 2 and ranks["physical_devices"] == 1
        assert (
            sum(x["decode"]["manifest"]["bytes"] for x in ranks["ranks"])
            == ranks["unique_bytes"] + ranks["replica_overhead"]
        )
        for i, x in enumerate(ranks["ranks"]):
            assert x["decode"]["manifest"]["owned"] == {
                "qkv": [i, i + 1],
                "out": [i, i + 1],
            }
            assert len(x["protocol"]["order"]) == len(x["protocol"]["rejected"]) == 5
            for row in x["decode"]["snapshots"]:
                for key in ("k", "v", "logits", "reference"):
                    snapshot(row[key])
        print(build, "verified")


if __name__ == "__main__":
    check()
