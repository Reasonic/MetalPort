"""Verify the saved M5 measurements and source/wheel comparison offline."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / "evidence"


def read(name, folder="round137"):
    return json.loads((ROOT / folder / (name + ".json")).read_text())


def verify():
    sw = read("m5")["software"]
    assert sw == read("validation")["software"] == read("generate")["software"]
    assert read("before")["software"] == read("m5", "round136")["software"]
    assert sw["runtime_sha256"] != read("before")["software"]["runtime_sha256"]
    assert (
        read("m5")["fastwan"]["video_sha256"]
        == read("m5", "round136")["fastwan"]["video_sha256"]
    )
    for mode in ("reserve", "packed"):
        for field in ("logits_sha256", "generated"):
            assert (
                read("generate")[mode][field]
                == read("generate", "round136")[mode][field]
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
        c["seed"] == 137033
        and sum(entry["passes"] for entry in c["suites"].values()) == 400
    )
    assert all("681 tests" in s for s in read("validation")["checks"].values())
    runs = read("results")
    import hashlib

    manifest = Path(__file__).with_name("inputs.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == runs["manifest_sha256"]
    assert runs["software"] == sw
    before = read("before")
    assert (
        "error" in before["models"]["mistral"]
        and "ModuleNotFoundError" in before["raft"]
    )
    for build in ("checkout", "wheel"):
        data = runs[build]
        for mode in ("dynamic", "source"):
            group = data[mode]
            assert len(group["extensions"]) == 11
            assert set(group["extensions"]) == set(before[mode]) - {
                "classifier",
                "pointcept",
            }
            assert all("Error" in s for s in before[mode].values())
            assert sum(row["launches"] for row in group["extensions"].values()) == 39
            assert max(row["max_error"] for row in group["extensions"].values()) < 1e-5
            assert group["pointcept"]["launches"] == 54
            point = group["pointcept"]["rows"]
            assert set(point) == {"17", "33", "79"}
            assert all(
                len(row) == 18 and max(row.values()) <= 2e-5 for row in point.values()
            )
            assert set(group["classifier"]) == {"26", "38", "50"}
            for name, row in group["classifier"].items():
                assert (
                    row["max_error"] == 0
                    and row["launches"] == {"26": 8, "38": 12, "50": 16}[name]
                )
                assert (
                    row["logits_sha256"]
                    == runs["checkout"]["source"]["classifier"][name]["logits_sha256"]
                )
                assert (
                    len(row["samples_ms"]) == 5
                    and median(row["samples_ms"]) == row["median_ms"] > 0
                )
        assert (
            data["raft"]["partial_tile"] == "rejected"
            and len(data["raft"]["rows"]) == 3
        )
        for row in data["raft"]["rows"]:
            assert len(row["errors"]) == 4 and max(row["errors"]) < 1e-4
        assert set(data["models"]) == {"mistral", "SmolLM2-135M", "pythia-31m"}
        assert data["models"]["mistral"]["windows"] == 6
        assert sum(row["top1"] for row in data["models"].values()) == 246
        for row in data["models"].values():
            assert row["calls"] == row["fused"] + row["fp32_mps"] > 0
            assert (
                len(row["max_logit_errors"]) == 3
                and max(row["max_logit_errors"]) < 2e-4
            )
        assert len(data["kernels"]) == 5
        for name, row in data["kernels"].items():
            assert len(row["errors"]) == 3 and max(row["errors"]) < 2e-5
            if name.endswith("_kernel"):
                assert row["candidates"] == [4, 4]
            else:
                assert (
                    row["calls"]["compiler/llvm_metal"]
                    == {"correlation": 9, "splat": 3}[name]
                )
    print(
        "Verified checkout and wheel results, 400 compatibility cases, Qwen logits and FastWan hash."
    )


if __name__ == "__main__":
    verify()
