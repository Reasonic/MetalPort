"""Offline consistency check for the committed M5 results. No torch required."""

import json
import math
import re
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


def verify_callers(folder, previous, before, after, literal):
    from benchmarks.cupy.callers import CALLERS

    old = checked(previous / "kernels.json", before, LOCK)
    missing = {r["id"] for r in old["rows"] if not r["compiled"]}
    assert len(missing) == 37
    summary = (ROOT / "benchmarks/cupy/RESTORED.md").read_text()
    checklist = [
        (status, int(i))
        for status, values in re.findall(
            r"^\| (✓|Open) \| [^|]+ \| ([0-9, ]+) \|$", summary, re.M
        )
        for i in values.split(",")
    ]
    assert sorted(i for _, i in checklist) == sorted(missing)
    assert {i for status, i in checklist if status == "Open"} == {5, 104}
    runs = []
    for name, sw in (
        ("before-callers", before),
        ("restored", after),
        ("repaired", after),
    ):
        report = checked(folder / (name + ".json"), sw, LOCK)
        assert report["caller_profiles"] == list(CALLERS)
        rows = report["rows"]
        assert len(rows) == 200
        repairs = {5, 104} if name == "repaired" else set()
        assert set(report.get("source_repairs", ())) == repairs
        for i, (r, c) in enumerate(zip(rows, cases(), strict=True)):
            assert (r["id"], r["repo"], r["name"]) == (i, c["repo"], c["name"])
            assert ("repair" in r) == (i in repairs)
            assert ("source_sha256" in r) == (i in repairs or i in CALLERS)
            if i in CALLERS:
                assert re.fullmatch("[0-9a-f]{64}", r["source_sha256"])
                if runs:
                    for k in ("source_sha256", "options"):
                        assert r[k] == runs[0]["rows"][i][k]
            assert r["compiled"] or r["reason"]
        assert sum(r["compiled"] for r in rows) == report["compiled"]
        runs.append(report)
    prior, restored, repaired = (
        {r["id"] for r in run["rows"] if r["compiled"]} for run in runs
    )
    all_ids = set(range(200))
    assert prior == (all_ids - missing) | {183}
    assert restored == all_ids - {5} and repaired == all_ids
    assert literal == restored - set(CALLERS)
    # NVRTC is an independent compile control. Match digests against
    # the original manifest and the exact source repair experiment.
    from validation.round123.nvrtc import IMAGE, WHEEL

    nv = load(folder / "nvrtc.json")
    assert nv["manifest"] == LOCK and nv["image"] == IMAGE and nv["wheel"] == WHEEL
    assert nv["nvrtc"] == "12.6.77" and nv["executed"] is False
    assert len(nv["rows"]) == 12
    assert {(r["id"], r["repaired"], r["arch"]) for r in nv["rows"]} == {
        (i, edited, arch)
        for i in (5, 104)
        for edited in (True, False)
        for arch in (75, 89, 90)
    }
    for r in nv["rows"]:
        i = r["id"]
        assert r["source"] == (
            runs[2]["rows"][i]["source_sha256"]
            if r["repaired"]
            else cases()[i]["digest"]
        )
        if i == 5 and not r["repaired"]:
            assert not r["compiled"]
            assert any("__cp_async_ca" in msg for msg in r["errors"])
            assert any("no operator" in msg for msg in r["errors"])
        else:
            assert r["compiled"] and re.fullmatch("[0-9a-f]{64}", r["ptx"])
    probes = checked(folder / "caller.json", after, LOCK)
    assert probes == load(folder / "wheel-caller.json")
    rows = probes["rows"]
    assert len(rows) == 76
    for variant in (0, 1):
        tests = [r for r in rows if r["variant"] == variant]
        assert Counter(r["id"] for r in tests) == Counter(missing) + Counter([104])
        for row in tests:
            i = row["id"]
            for layout in (row["grid"], row["block"]):
                assert 1 <= len(layout) <= 3 and all(
                    type(v) is int and v > 0 for v in layout
                )
            assert row["shared_bytes"] >= 0
            edited = row["config"].get("repair_sort", False) or row["config"].get(
                "snapshot", False
            )
            if edited:
                assert (i, row["config"]) in [
                    (5, {"snapshot": True}),
                    (104, {"repair_sort": True}),
                ]
            if i == 104 and not edited:
                assert not row["passed"] and row["expected_rejection"]
                assert row["reason"] == "Metal launch rejected: out of bounds"
            else:
                assert row["passed"] and math.isfinite(row["error"])
        assert sum(r["passed"] for r in tests) == 37
        assert sum(r["config"].get("snapshot", False) for r in tests) == 1
    print(
        "U04 caller profiles",
        len(prior),
        "->",
        len(restored),
        "/ 200, separate edited sweep",
        len(repaired),
    )
    print(
        "35 unedited numerical pairs, two edited pairs and two required bounds rejections"
    )


def main(*, latest=False, restored=False):
    latest = latest or restored
    previous = ROOT / "evidence/nextB" if restored else F
    frontier, cupy = F, C
    if latest:
        frontier = cupy = ROOT / "evidence/nextB"
    if restored:
        frontier = cupy = ROOT / "evidence/restore"
    if not __debug__:
        raise ValueError("Enable assertions for the verifier")
    old = load(previous / "m5.json" if latest else ROOT / "evidence/round204/m5.json")
    new = load(frontier / "m5.json")
    before, after = old["software"], new["software"]
    assert before["runtime_sha256"] != after["runtime_sha256"]
    assert old["fastwan"]["video_sha256"] == new["fastwan"]["video_sha256"]
    assert checked(frontier / "validation.json", after)["seed"] == (
        237033 if restored else 235033 if latest else 234033
    )
    assert (
        sum(
            s["passes"]
            for s in load(frontier / "compatibility.json")["suites"].values()
        )
        == 400
    )
    gen = load(frontier / "generate.json")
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
        prev = cupy / "before.json" if raw else frontier / "before" / (suite + ".json")
        if restored:
            prev = previous / ("kernels.json" if raw else suite + ".json")
            if suite == "U03":
                rerun = checked(
                    previous / "control-U03.json", load(F / "m5.json")["software"], CUDA
                )
        elif latest:
            prev = C / "kernels.json" if raw else F / (suite + ".json")
            if suite == "U03":
                prev = frontier / "control-U03.json"
                baseline = checked(F / "U03.json", before, CUDA)
                rerun = checked(prev, before, CUDA)
                assert [x["passed"] for x in baseline["rows"]] == [
                    x["passed"] for x in rerun["rows"]
                ]
        curr = cupy / "kernels.json" if raw else frontier / (suite + ".json")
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
        prev = cupy / "before-num.json" if raw else frontier / "before/wrappers.json"
        if restored:
            prev = previous / ("numerical.json" if raw else "wrappers.json")
        elif latest:
            prev = C / "numerical.json" if raw else F / "wrappers.json"
        curr = cupy / "numerical.json" if raw else frontier / "wrappers.json"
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
    previous_models = C / "models-source.json" if latest else C / "before-models.json"
    if restored:
        previous_models = previous / "models-source.json"
    old_models = checked(previous_models, before)["rows"]
    assert sum(r["passed"] for r in old_models) == (20 if latest else 14)
    controls = None
    for mode in ("source", "dynamic"):
        models = checked(cupy / f"models-{mode}.json", after)
        assert models["mode"] == mode
        rows = models["rows"]
        assert len({str(x["model"]) for x in rows}) == len(rows) == 20
        assert [r["model"] for r in rows] == [r["model"] for r in old_models]
        assert all(
            r["calls"] > 0 and r["passed"] and math.isfinite(r["error"]) for r in rows
        )
        dec = checked(frontier / f"decoders-{mode}.json", after)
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
            r = checked(frontier / mode / f"rank-{rank}.json", after)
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
            loss = load(frontier / mode / f"loss-{rank}.json")
            assert (
                loss["rejected"] == 6 and loss["rank"] == rank and loss["mode"] == mode
            )
            assert loss["device"] == "mps" and loss["fallback"] == "0"
            assert all(
                loss[k] for k in ("recovered", "no_reuse", "restored", "untouched")
            )
        print(mode, "P15 20 prompt batches, U16 200 collectives and peer recovery")
    if latest:
        assert len(passes["U01"]) == len(passes["U03"]) == 200
        limits = checked(frontier / "boundaries.json", after, CUDA)
        assert limits == load(frontier / "wheel-boundaries.json")
        assert limits["stride"]["output"] == [1, 1, 1, 1, 1]
        assert limits["stride"]["reference"] == [1, 0, 1, 0, 1]
        assert limits["reduction"]["rejected"] and limits["reduction"]["blocks"] == 2
        if restored:
            verify_callers(frontier, previous, before, after, passes["U04"])
        else:
            assert len(passes["U04"]) == 163
            # Ensure every rejection appears exactly once in the published table.
            report_text = Path(__file__).with_name("NEXT.md").read_text()
            documented = []
            for count, entries in re.findall(
                r"^\| (\d+) \| ([\d, ]+) \|", report_text, re.M
            ):
                ids = [int(i) for i in entries.split(",")]
                assert len(ids) == int(count)
                documented.extend(ids)
            assert sorted(documented) == sorted(set(range(200)) - passes["U04"])
        for stem, size, manifest in (
            ("hosts", 48, CUDA),
            ("extra", 12, LOCK),
            ("context", 4, LOCK),
        ):
            report = checked(frontier / (stem + ".json"), after, manifest)
            assert report == load(frontier / ("wheel-" + stem + ".json"))
            rows = report["rows"]
            assert (
                len({(r["id"], r["n"], r.get("variant")) for r in rows})
                == len(rows)
                == size
            )
            assert all(r["passed"] and math.isfinite(r["error"]) for r in rows)
            ids = {r["id"] for r in rows}
            if stem == "hosts":
                assert len(ids) == 24 and all(r["calls"] > 0 for r in rows)
                assert all(not rerun["rows"][i]["passed"] for i in ids)
            elif stem == "extra":
                assert ids == {27, 114, 164, 178} and ids <= passes["U04"]
            else:
                assert ids == {98, 183} and all(r["options"] for r in rows)
                assert ids.isdisjoint(passes["U04"])
            print(stem, len(rows), "source and wheel")
    print("Verified the extended M5 reports")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Compare the latest extended results to the previous M5 run",
    )
    parser.add_argument(
        "--restored",
        action="store_true",
        help="Audit the restored profiles and separate recovery experiments",
    )
    main(**vars(parser.parse_args()))
