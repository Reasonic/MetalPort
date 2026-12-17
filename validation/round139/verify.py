"""Offline consistency checks for all five rounds and the final build."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "evidence"
SUITES = dict(U01=100, U02=100, U03=50, U04=50, U07=100)
LAUNCHES = dict(
    activations=45, vision=10, sparse=18, splat=12, interpolate=26, frequency=6, gates=6
)


def read(name, folder="round139"):
    return json.loads((ROOT / folder / (str(name) + ".json")).read_text())


def cases(name, d):
    if name == "decoders":
        assert set(d) == {"olmo2", "granite", "phi3"} and d["phi3"]["windows"] == 6
        for v in d.values():
            assert v["top1"] == 82 and v["calls"] == v["fused"] == 6
            assert len(v["max_logit_errors"]) == 3 and max(v["max_logit_errors"]) < 2e-6
        return
    assert d["counts"]["compiler/llvm_metal"] == LAUNCHES[name]
    if name == "interpolate":
        assert (
            d["params"] == 7610715 and len(d["errors"]) == 2 and max(d["errors"]) < 1e-4
        )
        return
    rows = d["rows"]
    if name == "activations":
        assert len(rows) == 9
        rows = rows.values()
    if name == "vision":
        assert (
            d["divergent_forward"] == "rejected"
            and d["counts"]["compiler/packed_sizes"] == 1
        )
        assert (
            max(d["packed_backward"]) < 1e-4
            and max(r["upstream_gradient_gap"] for r in rows) > 0.01
        )
    if name == "sparse":
        assert d["counts"]["compiler/split_export"] == 5
    assert (
        len(rows)
        == dict(activations=9, vision=3, sparse=3, splat=2, frequency=3, gates=6)[name]
    )
    for item in rows:
        errs = item["errors"]
        if isinstance(errs, dict):
            errs = list(errs.values())
        if name == "frequency":
            assert errs[0] < 1e-5 and errs[1] < 0.003
        else:
            assert max(errs) < (1e-4 if name == "vision" else 3e-5)


def verify():
    sw = read("m5")["software"]
    before = read("before")
    assert before["software"] == read("m5", "round138")["software"]
    assert set(before["failures"]) == set(LAUNCHES)
    cases("decoders", before["decoders"])
    c = read("compatibility")
    replay = read("replay")
    manifest = Path(__file__).with_name("inputs.json").read_bytes()
    assert replay["manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
    assert (
        sw
        == read("validation")["software"]
        == read("generate")["software"]
        == replay["software"]
    )
    assert (
        read("m5")["fastwan"]["video_sha256"]
        == read("m5", "round138")["fastwan"]["video_sha256"]
    )
    for mode in ("reserve", "packed"):
        for key in ("generated", "logits_sha256"):
            assert (
                read("generate")[mode][key] == read("generate", "round138")[mode][key]
            )
    assert (
        c["runtime"]
        == read("validation")["compatibility_runtime"]
        == read(143)["runtime"]
    )
    assert (
        c["seed"] == 143033
        and not c["implicit_fallback"]
        and {k: v["passes"] for k, v in c["suites"].items()} == SUITES
    )
    for r, items in enumerate(
        (
            ("activations",),
            ("vision",),
            ("sparse",),
            ("splat", "interpolate"),
            ("frequency", "gates", "decoders"),
        ),
        139,
    ):
        d = read(r)
        assert (
            d["seed"] == r * 1000 + 33
            and not d["implicit_fallback"]
            and d["suites"] == SUITES
        )
        assert d["lock"] == c["lock"] and d["harness"] == c["harness"]
        for name in items:
            for mode in ("dynamic", "source"):
                cases(name, d[name][mode])
                for build in ("source", "wheel"):
                    cases(name, replay[build][name][mode])
    print("Verified five 400-case runs and all 32 final replay groups.")


if __name__ == "__main__":
    verify()
