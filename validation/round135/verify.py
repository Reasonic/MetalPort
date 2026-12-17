"""Check saved evidence for source compatibility, execution and numerical agreement."""

from pathlib import Path
import json
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / "evidence"


def read(name, folder="round135"):
    return json.loads((ROOT / folder / (name + ".json")).read_text())


def verify():
    bench = read("m5")
    old = read("before")
    assert old["runtime"] == read("m5", "round134")["software"]
    assert len(old["rejected"]) == 5
    assert (
        bench["fastwan"]["video_sha256"]
        == read("m5", "round134")["fastwan"]["video_sha256"]
    )
    sw = bench["software"]
    assert sw == read("validation")["software"] == read("generate")["software"]
    gen = read("generate")
    for path in ("reserve", "packed"):
        assert gen[path]["generated"] == read("generate", "round134")[path]["generated"]
        assert (
            gen[path]["logits_sha256"]
            == read("generate", "round134")[path]["logits_sha256"]
        )
    runs = read("segment")
    assert runs["final"]["runtime"] == sw
    assert runs["baseline"]["runtime"]["runtime_sha256"] != sw["runtime_sha256"]
    hashes = set()
    for placement in ("dynamic", "source"):
        timings = []
        for variant in ("baseline", "final"):
            row = runs[variant][placement]
            assert row["parameters"] == 7767729 and row["classes"] == 13
            assert row["top1"] == row["points"] == 4096 and row["max_abs"] == 0.0
            assert row["calls"]["compiler/project_extension"] == 1
            assert row["calls"]["compiler/llvm_metal"] == 288
            hashes.add(row["logits_sha256"])
            samples = row["forward_s"]
            assert len(samples) == 6 and all(t > 0 for t in samples)
            assert row["warm_median_ms"] == 1000 * median(samples[1:])
            timings.append(row["warm_median_ms"])
        print(
            f"{placement} {timings[0]:.2f} to {timings[1]:.2f} ms, {timings[0] / timings[1]:.2f}×"
        )
    assert len(hashes) == 1
    p, c = read("point"), read("chamfer")
    assert p["runtime"] == sw == c["runtime"]
    assert "out of bounds" in p["rollback"]
    assert p["calls"]["compiler/llvm_metal"] == 30 and len(p["rows"]) == 3
    for shape in p["rows"]:
        results = shape["results"]
        assert len(results) == 10
        assert all(0 <= e < 2e-5 for r in results.values() for e in r["max_abs"])
        assert results["knnquery_cuda"]["max_abs"][0] == 0
        assert results["furthestsampling_cuda"]["max_abs"][1] == 0
    assert len(c["rows"]) == 24 and len(c["rejected"]) == 8
    assert c["calls"]["compiler/shared_spill"] > 0
    assert all(
        r["preserved"] and "shared-memory hazard" in r["reason"] for r in c["rejected"]
    )
    for case in c["rows"]:
        errors = case["max_abs"]
        assert (
            len(errors) == 6
            and errors[2:4] == [0, 0]
            and all(0 <= e < 2e-5 for e in errors)
        )
    assert len({(r["d"], r["m"], r["n"]) for r in c["rows"] + c["rejected"]}) == 32
    suite = read("compatibility")
    assert suite["implicit_fallback"] is False
    for name, n in dict(U01=100, U02=100, U03=50, U04=50, U07=100).items():
        result = suite["suites"][name]
        assert len(result["rows"]) == result["passes"] == n and all(
            r["passed"] for r in result["rows"]
        )
    print(
        "Verified all ten exports, Chamfer outcomes, model controls and compatibility cases"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify()
