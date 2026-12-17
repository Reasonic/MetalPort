"""Verify the saved M5 measurements and source/wheel comparison offline."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / "evidence"


def read(name, folder="round136"):
    return json.loads((ROOT / folder / (name + ".json")).read_text())


def verify():
    sw = read("m5")["software"]
    assert sw == read("validation")["software"] == read("generate")["software"]
    assert read("before")["software"] == read("m5", "round135")["software"]
    assert sw["runtime_sha256"] != read("before")["software"]["runtime_sha256"]
    assert (
        read("m5")["fastwan"]["video_sha256"]
        == read("m5", "round135")["fastwan"]["video_sha256"]
    )
    for mode in ("reserve", "packed"):
        for field in ("logits_sha256", "generated"):
            assert (
                read("generate")[mode][field]
                == read("generate", "round135")[mode][field]
            )
    c = read("compatibility")
    # The compatibility harness hashes text digests of .py and .metal
    # files. The community suite uses binary digests and also includes .cu.
    assert (
        c["runtime"] == read("validation")["compatibility_runtime"]
        and not c["implicit_fallback"]
    )
    for name, count in dict(U01=100, U02=100, U03=50, U04=50, U07=100).items():
        item = c["suites"][name]
        assert len(item["rows"]) == item["passes"] == count and all(
            r["passed"] for r in item["rows"]
        )
    assert (
        c["seed"] == 136033
        and sum(entry["passes"] for entry in c["suites"].values()) == 400
    )
    assert all("676 tests" in s for s in read("validation")["checks"].values())
    runs = read("results")
    assert runs["software"] == sw
    for target in ("source", "wheel"):
        data = runs[target]
        for name, entry in data["cloud"].items():
            assert entry["counts"]["compiler/llvm_metal"] == (
                48 if name == "pointnet2" else 27
            )
            assert len(entry["errors"]) == 3
            for row in entry["errors"].values():
                assert (
                    len(row) == (13 if name == "pointnet2" else 10)
                    and max(row.values()) <= 2e-5
                )
        assert len(data["cloud"]) == 3
        for name, entry in data["models"].items():
            assert entry["top1"] == 43 and max(entry["max_logit_errors"]) < 2e-4
            assert entry["fused"] + entry["fp32_mps"] == entry["calls"]
        assert sum(entry["calls"] for entry in data["models"].values()) == 27
        assert data["models"]["pythia-14m"]["fp32_mps"] == 18
        assert data["kernels"]["sepconv"]["calls"]["cupy/resident_mixed"] == 3
        assert len(data["kernels"]) == 5
        assert data["kernels"]["fla"]["candidates"] == [4, 4]
        for row in data["kernels"].values():
            assert len(row["errors"]) == 3
            assert (
                max(max(e) if isinstance(e, list) else e for e in row["errors"]) < 2e-5
            )
        for placement in ("source", "dynamic"):
            for name, entry in data[placement].items():
                assert entry["sha256"] == runs["source"]["source"][name]["sha256"]
                assert entry["max_error"] == 0 and entry["launches_per_pass"] == 4
                assert len(entry["warm_ms"]) == 3 and entry["median_ms"] == median(
                    entry["warm_ms"]
                )
            assert data[placement]["parts"]["shape"] == [1, 2048, 50]
    print("Verified two builds, both placements, five suites and saved output hashes.")


if __name__ == "__main__":
    verify()
