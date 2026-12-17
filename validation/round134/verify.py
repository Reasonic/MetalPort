"""Check the recorded before/after measurements without a GPU or model downloads."""

from itertools import product
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / "evidence"


def read(name, folder="round134"):
    return json.loads((ROOT / folder / (name + ".json")).read_text())


def verify():
    m5, prior = read("m5"), read("m5", "round133")
    assert m5["fastwan"]["video_sha256"] == prior["fastwan"]["video_sha256"]
    for kind, expected in [("", (1, 8)), ("mod-", (0, 5))]:
        old, new = read(kind + "before"), read(kind + "after")
        assert old["runtime"] == prior["software"]
        assert new["runtime"] == m5["software"]
        a, b = old["results"], new["results"]
        assert a.keys() == b.keys() and len(b) == expected[1]
        counts = tuple(sum("error" not in item for item in r.values()) for r in (a, b))
        assert counts == expected
        print(kind or "models", counts)

    models = read("after")["results"].values()
    assert sum(r["source"] == "checkpoint" for r in models) == 5
    assert all(r["calls"]["compiler/hf_attention"] > 0 for r in models)
    assert sum(r["calls"]["compiler/hf_attention"] for r in models) == 104
    outputs = [c for r in models for c in r["comparisons"]]
    assert all(0 <= c["relative_l2"] < 3e-4 for c in outputs)
    choices = [c for c in outputs if c["top1"] is not None]
    assert sum(c["positions"] for c in choices) == 48
    assert all(c["positions"] == c["top1"] for c in choices)

    modules = read("mod-after")["results"]
    for name, count in (("eccoshift", 8), ("dehaze", 8), ("assa", 4)):
        r = modules[name]
        assert r["calls"]["cupy/resident_launch"] == len(r["errors"]) == count
        assert all(0 <= e < 3e-6 for e in r["errors"])
    for name in ("layernorm", "gated"):
        assert [r["width"] for r in modules[name]] == [117, 128, 1031]
        assert all(0 <= r["max_error"] < 2e-6 for r in modules[name])

    cache = read("cache")
    assert cache["runtime"] == read("gradients")["runtime"] == m5["software"]
    assert len(read("gradients")["cases"]) == 54
    assert cache["calls"]["compiler/physical_cache"] == 192
    assert cache["calls"]["compiler/strided_physical_cache"] == 128
    cases = cache["cases"]
    expected = set(product(range(3), *[(False, True)] * 6))
    assert (
        len(cases) == len(expected) and {tuple(r["options"]) for r in cases} == expected
    )
    for r in cases:
        keys = {"output", "storage"}
        if r["options"][-1]:
            keys.add("lse")
        assert r["max_abs"].keys() == keys
        assert all(0 <= x < 5.43e-7 for x in r["max_abs"].values())

    old, new = read("storage-before"), read("storage-after")
    assert old["runtime"] == prior["software"] and new["runtime"] == m5["software"]
    for length, a, b in zip(
        [4096, 8192, 16384, 32512], old["cases"], new["cases"], strict=True
    ):
        assert length == a["prefix"] == b["prefix"]
        assert a["output_sha256"] == b["output_sha256"]
        assert a["extra_kv_bytes"] == (length + 1) * 2 * 2 * 128 * 4
        assert b["reuses_both"] and b["extra_kv_bytes"] == 0
        for row in (a, b):
            assert len(row["samples_ms"]) == 15
            assert median(row["samples_ms"]) == row["median_ms"] > 0
        print(f"{length:,} tokens   {a['median_ms'] / b['median_ms']:.2f}×")

    suite = read("compatibility")
    assert suite["implicit_fallback"] is False
    for name, n in dict(U01=100, U02=100, U03=50, U04=50, U07=100).items():
        results = suite["suites"][name]
        assert results["passes"] == len(results["rows"]) == n
        assert all(r["passed"] for r in results["rows"])
    print("Verified comparison, cache matrix and five compatibility suites")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    verify()
