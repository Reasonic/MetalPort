"""Offline consistency check for the committed M5 results. No torch required."""

import json
import math
from collections import Counter
from pathlib import Path

from benchmarks.cupy.run import LOCK, cases
from benchmarks.frontier.fetch import CUDA, TRITON, locked

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "evidence/frontier"
C = ROOT / "evidence/cupy"


def load(p):
    return json.loads(p.read_bytes())


def checked(p, software, manifest=None):
    result = load(p)
    assert result["software"] == software and result["implicit_fallback"] is False, p
    if manifest is not None:
        assert result["manifest"] == manifest, p
    return result


def main():
    if not __debug__:
        raise ValueError("Enable assertions for the verifier")
    old = load(ROOT / "evidence/round204/m5.json")
    new = load(F / "m5.json")
    before, after = old["software"], new["software"]
    assert before["runtime_sha256"] != after["runtime_sha256"]
    assert old["fastwan"]["video_sha256"] == new["fastwan"]["video_sha256"]
    assert checked(F / "validation.json", after)["seed"] == 234033
    assert (
        sum(s["passes"] for s in load(F / "compatibility.json")["suites"].values())
        == 400
    )
    gen = load(F / "generate.json")
    assert gen["software"] == after
    for key in ("generated", "logits_sha256"):
        assert (
            gen["reserve"][key]
            == gen["packed"][key]
            == load(ROOT / "evidence/round129/generate.json")["reserve"][key]
        )
    assert len(gen["reserve"]["generated"]) == 32
    cuda = locked("cuda.json", CUDA)
    triton = locked("triton.json", TRITON)
    cp = cases()
    assert len(cuda) == len(triton) == len(cp) == 200
    assert sum(not x["known"] for x in cuda) == 164
    assert len({x["repo"].lower() for x in triton}) == 200
    assert len({x["repo"].lower() for x in cp}) == 161
    passes = {}
    for suite in ("U01", "U02", "U03", "U04", "U07"):
        manifest = {"U01": CUDA, "U03": CUDA, "U04": LOCK, "U02": TRITON}.get(suite)
        raw = suite == "U04"
        flag = "compiled" if raw else "passed"
        prev = C / "before.json" if raw else F / "before" / (suite + ".json")
        curr = C / "kernels.json" if raw else F / (suite + ".json")
        groups = []
        for p, sw in ((prev, before), (curr, after)):
            result = checked(p, sw, manifest)
            rows = result["rows"]
            assert [x["id"] for x in rows] == list(range(200))
            ok = {x["id"] for x in rows if x[flag]}
            assert len(ok) == result[flag] and all(
                x[flag] or x.get("reason") for x in rows
            )
            if raw:
                assert all(
                    (x["repo"], x["name"]) == (y["repo"], y["name"])
                    for x, y in zip(rows, cp)
                )
            if suite in ("U01", "U03"):
                assert all(r["known"] == c["known"] for r, c in zip(rows, cuda))
            if suite in ("U02", "U07"):
                assert all(
                    x["calls"] > 0 and math.isfinite(x["error"])
                    for x in rows
                    if x[flag]
                )
            if suite == "U07":
                assert (
                    len(
                        {
                            tuple(
                                x[k]
                                for k in (
                                    "b",
                                    "h",
                                    "kv",
                                    "m",
                                    "n",
                                    "d",
                                    "dv",
                                    "dtype",
                                    "mode",
                                )
                            )
                            for x in rows
                        }
                    )
                    == 200
                )
                assert all(
                    x["error"]
                    < dict(float32=5e-6, float16=0.001, bfloat16=0.008)[x["dtype"]]
                    for x in rows
                )
            groups.append(ok)
        assert groups[0] <= groups[1], (suite, "regression", groups[0] - groups[1])
        passes[suite] = groups[1]
        print(suite, len(groups[0]), "->", len(groups[1]), "/ 200")
        if suite in ("U01", "U03"):
            print(
                "  New sources", sum(not cuda[i]["known"] for i in groups[1]), "/ 164"
            )
        if len(groups[1]) < 200:
            print(
                "  Most common first failures",
                Counter(x["reason"] for x in rows if not x[flag]).most_common(3),
            )
    assert len(passes["U02"]) == len(passes["U07"]) == 200
    for raw in (True, False):
        manifest = LOCK if raw else CUDA
        prev = C / "before-num.json" if raw else F / "before/wrappers.json"
        curr = C / "numerical.json" if raw else F / "wrappers.json"
        a = checked(prev, before, manifest)["rows"]
        b = checked(curr, after, manifest)["rows"]
        keys = [(r["id"], r["n"]) for r in b]
        assert keys == [(r["id"], r["n"]) for r in a]
        assert len(set(keys)) == len(keys) == (42 if raw else 40)
        assert set(Counter(k for k, n in keys).values()) == {2}
        assert all(x["passed"] and math.isfinite(x["error"]) for x in b)
        if raw:
            assert all(k in passes["U04"] for k, n in keys)
        else:
            assert all(
                k in passes["U01"] & passes["U03"] and not cuda[k]["known"]
                for k, n in keys
            )
            assert all(x["calls"] > 0 for x in b)
        assert load(curr) == load(curr.with_name("wheel-" + curr.name))
        print(curr.name, sum(x["passed"] for x in a), "->", len(b))
    old_models = checked(C / "before-models.json", before)["rows"]
    assert sum(r["passed"] for r in old_models) == 14
    controls = None
    for mode in ("source", "dynamic"):
        models = checked(C / f"models-{mode}.json", after)
        assert models["mode"] == mode
        rows = models["rows"]
        assert len({str(x["model"]) for x in rows}) == len(rows) == 20
        assert [r["model"] for r in rows] == [r["model"] for r in old_models]
        assert all(
            r["calls"] > 0 and r["passed"] and math.isfinite(r["error"]) for r in rows
        )
        dec = checked(F / f"decoders-{mode}.json", after)
        assert dec["mode"] == mode
        d = dec["rows"]
        assert len({r["name"] for r in d}) == len(d) == 20
        assert all(
            r["passed"] and r["top1"] == 118 and r["calls"] + r["native_calls"] == 6
            for r in d
        )
        assert (
            sum(r["backend"] == "flex_attention" and r["calls"] == 6 for r in d) == 18
        )
        assert sum(r["backend"] == "sdpa" and r["native_calls"] == 6 for r in d) == 2
        print(
            mode,
            "classifiers",
            len(rows),
            "decoder top-1 positions",
            sum(x["top1"] for x in d),
        )
        for rank in (0, 1):
            r = checked(F / mode / f"rank-{rank}.json", after)
            assert r["rank"] == rank and r["mode"] == mode and r["physical_gpus"] == 1
            assert r["collectives"] == list(range(1, 201)) and r["rejections"] == 5
            assert r["parameters"] == 3875584 and 0 < r["local"] < r["parameters"]
            assert [p["shape"] for p in r["prompts"]] == [
                [1 + i // 10, 1 + i % 10] for i in range(20)
            ]
            ids = [p["ids"] for p in r["prompts"]]
            assert sum(len(seq) for batch in ids for seq in batch) == 150
            if controls is None:
                controls = ids
            assert ids == controls
            assert all(0 <= p["relative_error"] < 1e-4 for p in r["prompts"])
        for rank in (0, 2):
            loss = load(F / mode / f"loss-{rank}.json")
            assert (
                loss["rejected"] == 6 and loss["rank"] == rank and loss["mode"] == mode
            )
            assert loss["device"] == "mps" and loss["fallback"] == "0"
            assert all(
                loss[k] for k in ("recovered", "no_reuse", "restored", "untouched")
            )
        print(mode, "P15 20 prompt batches, U16 200 collectives and peer recovery")
    print("Verified the extended M5 reports")


if __name__ == "__main__":
    main()
