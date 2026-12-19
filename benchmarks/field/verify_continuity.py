"""Audit recorded compatibility evidence offline. This does not run the GPU tests."""

import json
from pathlib import Path

from .verify_binary import verify as verify_binary

BASE = Path(__file__).resolve().parents[2] / "evidence" / "field" / "continuity"
BUILDS = ("2.9.1", "2.14.0")


def read(name):
    return json.loads((BASE / f"{name}.json").read_bytes())


def total(rows, field):
    return sum(row[field] for row in rows)


def matched(rows):
    return total(rows, "matched"), total(rows, "total")


def check_order(binary, order):
    assert not binary["implicit_fallback"] and not order["implicit_fallback"]
    assert order["seed"] == binary["seed"]
    assert order["software"]["torch"] == binary["software"]["torch"]
    assert len(order["rows"]) == 12 and order["repeat"] == 256
    layouts = ("plain.fatbin", "mixed.fatbin", "packed.fatbin")
    assert {(r["layout"], r["trial"]) for r in order["rows"]} == {
        (layout, trial) for layout in layouts for trial in range(4)
    }
    for row in order["rows"]:
        histogram = row["histogram"]
        assert row["forward"] == bool(row["trial"] % 2)
        assert all(type(n) is int and n > 0 for _, n in histogram)
        assert sum(n for _, n in histogram) == 256
        assert len(histogram) == len(dict(histogram))
        expected = ({2**-22}, {0}, {2**-22, 2**-21}, {0})[row["trial"]]
        assert set(dict(histogram)) == expected
    verify_binary(binary, atomic_order=order)
    assert binary["field_totals"]["cubin"] == 72


def check_compilers(version):
    binary = read(f"sm89-{version}")
    check_order(binary, read(f"atomic-order-{version}"))
    wheel = read(f"wheel-sm89-{version}")
    order = read(f"wheel-order-{version}")
    assert wheel["software"] == order["software"]
    assert wheel["field_totals"] == binary["field_totals"]
    for before, after in zip(binary["rounds"], wheel["rounds"], strict=True):
        for src, dst in zip(before["rows"], after["rows"], strict=True):
            assert src["sha256"] == dst["sha256"]
            assert src["results"]["cubin"] == dst["results"]["cubin"]
            if src["panel"] == "primary" and src["id"] == 150:
                assert order["sha256"] == {
                    k: v
                    for k, v in dst["sha256"].items()
                    if k in ("plain.fatbin", "mixed.fatbin", "packed.fatbin")
                }
    check_order(wheel, order)
    stride = read(f"stride-{version}")["rows"]
    ids = {(r["panel"], r["id"]) for r in stride}
    assert len(ids) == 30 and len(stride) == 128 * 30
    assert {(r["panel"], r["id"], r["repeat"]) for r in stride} == {
        (*entry, repeat) for entry in ids for repeat in range(128)
    }
    assert total(stride, "launches") == 30720 and total(stride, "guards") == 32764
    software = read(f"software-{version}")
    for name in ("U03", "U02"):
        panel = software[name]
        assert panel["entries"] == 200 and panel["calls"] == 200 * 256
        assert panel["implicit_fallback"] is False
    assert total(software["reductions"], "calls") == 41400
    assert total(software["callers"]["rows"].values(), "count") == 320
    stress = read(f"stress-{version}")
    report = {}
    for kind in ("direct", "cupy", "extensions", "triton"):
        row = stress[kind]
        counts = row.get("passed", row.get("passes"))
        assert len(counts) == (400 if kind in ("direct", "cupy") else 200)
        assert min(counts.values()) > 0 and row["implicit_fallback"] is False
        assert not row.get("failed", row.get("failures"))
        report[kind] = sum(counts.values()) + sum(row.get("secondary", {}).values())
    print(version, "compiler stress calls", report)


def check_replay(version):
    report = read(f"replay-{version}")
    views = report["views"]["by_dtype"]
    assert len(views) == 3
    assert all(
        r["exact"] == r["rejected"] == r["restored"] == 16000 for r in views.values()
    )
    models = report["vision"]["rows"]
    assert len(models) == 14 and all(r["exact"] == r["restored"] == 32 for r in models)
    votes = read(f"ensemble-{version}")["rows"]
    assert len(votes) == 7
    assert all(
        r["exact"] == r["rejected"] == 96
        and r["votes"] == 1680
        and r["maximum_relative"] < 1e-5
        for r in votes
    )
    for name, reference, trials in (
        ("ensemble", votes, 48),
        ("stochastic", models, 20),
    ):
        installed = read(f"wheel-{name}-{version}")
        assert installed["seed"] == 817245 and not installed["implicit_fallback"]
        assert installed["software"]["torch"] == version
        for row, original in zip(installed["rows"], reference, strict=True):
            assert row["sha256"] == original["sha256"]
            assert row["exact"] == trials
            if name == "ensemble":
                assert row["rejected"] == trials and row["votes"] == 840
                assert 0 <= row["maximum_relative"] < 1e-5
            else:
                assert row["state"] == original["state"] and row["restored"] == trials
    for group in read(f"collectives-{version}"):
        assert group["physical_gpus"] == 1
        assert len(group["rows"]) in (2, 4)
        assert all(
            r["calls"] == 900 and r["rejected"] == r["recovered"] == 8
            for r in group["rows"]
        )
    suffix = "" if version == "2.9.1" else "-" + version
    classes = read("onnx-classifiers" + suffix)
    assert len(classes["rows"]) == 21 and all(
        r["onnx"]["passed"] for r in classes["rows"]
    )
    runs = [
        run
        for model in read("onnx-transformers" + suffix)["rows"]
        for run in model["runs"]
    ]
    assert len(runs) == 27 and all(
        r["eager"]["passed"] and r["ort"]["passed"] for r in runs
    )
    for family, count in (("audio", 4), ("vision", 9), ("text", 7), ("extra-text", 9)):
        report = read(f"encoder-{family}-{version}")
        installed = read(f"wheel-{family}-{version}")
        assert report["seed"] != installed["seed"]
        weights = {(m["model"], m["weights"]) for m in report["rows"]}
        assert len(weights) == count
        for data, batches in ((report, [1, 2, 3]), (installed, [4])):
            assert (
                data["software"]["torch"] == version and not data["implicit_fallback"]
            )
            assert len(data["rows"]) == count
            assert {(m["model"], m["weights"]) for m in data["rows"]} == weights
            for model in data["rows"]:
                assert [r["batch"] for r in model["runs"]] == batches
                for trial in model["runs"]:
                    assert all(
                        trial[k]["passed"] and 0 <= trial[k]["relative"] < 5e-5
                        for k in ("eager", "ort")
                    )
    recurrent = read(f"recurrent-{version}")
    assert not recurrent["fallback"] and len(recurrent["cli"]["ids"]) == 8
    assert matched(recurrent["rows"]) == (6760, 6760)
    control = read(f"wheel-tie-{version}")
    assert control["seed"] == 652201 and control["steps"] == 64
    assert control["packed"] and not control["fallback"]
    (case,) = control["rows"]
    assert case["index"] == 61 and case["total"] == 325
    if version == "2.14.0":
        assert case["matched"] == 324
        assert (
            case["first_difference"]
            == read("packed-retry")["rows"][0]["first_difference"]
        )
    else:
        assert case["matched"] == 325 and case["first_difference"] is None
    for kind, count, expected in (
        ("packed", 146, 33280),
        ("additional-packed", 98, 11352),
        ("wheel-packed", 34, 15480),
    ):
        panel = read(f"{kind}-{version}")
        assert panel["packed"] and not panel["fallback"] and len(panel["rows"]) == count
        difference = int(kind == "packed" and version == "2.14.0")
        assert matched(panel["rows"]) == (expected - difference, expected)
        for row in panel["rows"]:
            assert row["total"] == row["batch"] * (panel["steps"] + 1)
            assert max(row[k] for k in ("conv", "ssm", "relative", "prefill")) < 1e-3


def check_attention(version):
    models = read(f"replay-{version}")["second_derivatives"]["rows"]
    assert total(models.values(), "runs") == 464
    curvature = read(f"curvature-{version}")
    assert total(curvature["peak"], "count") == 5760
    assert all(not r["misses"] for r in curvature["peak"])
    inverse = curvature["inverse"]["accurate"]
    assert inverse["count"] == 1680 and not inverse["misses"]
    panels = read(f"training-{version}")
    maps = [
        row
        for group in panels
        if group["backend"] == "score-map"
        for row in group["rows"]
    ]
    assert total(maps, "count") == 21344
    assert all(
        r["passed"] and not r["misses"] and max(r["max_relative"].values()) < 5e-4
        for r in maps
    )
    reports = read(f"maps-{version}")
    for key in (
        "streaming",
        "native_before",
        "trig_fix",
        "stable",
        "ordinary",
        "compensated",
        "fresh",
    ):
        rows = reports[key]
        assert len(rows) == 12 and total(rows, "count") == 3600
        assert all(
            r["software"]["torch"] == version
            and not r["implicit_fallback"]
            and r["count"] == r["samples"] == sum(r["modes"].values())
            and r["second"]
            and r["peak"]
            and r["failed"] == len(r["misses"])
            for r in rows
        )
        print(version, key, "gradient misses", total(rows, "failed"))
    assert not total(reports["streaming"], "failed")
    assert not total(reports["compensated"], "failed")
    assert not total(reports["fresh"], "failed")
    assert total(reports["stable"], "failed") == 1
    assert total(reports["ordinary"], "failed") == 60
    selector = read("selector-" + version)
    assert (
        selector["count"] == 256 and not selector["misses"] and selector["compensated"]
    )


def check_decoder_controls():
    series = read("decode-series")

    def key(r):
        args = r["opts"]
        return (BUILDS[r["version"]], r["model"], int(args[args.index("--seed") + 1]))

    def subset(kind):
        rows = [r for r in series if r["kind"] == kind]
        distinct = {key(r): r for r in rows}
        assert len(distinct) == len(rows)
        return distinct

    candidates = subset("candidate")
    staged = subset("staged")
    ordered = subset("ordered")
    assert len(series) == len(candidates) + len(staged) + len(ordered)
    failures = {k: r for k, r in candidates.items() if not r["passed"]}
    assert len(candidates) == 448 and len(failures) == 36 and len(ordered) == 19
    assert total(candidates.values(), "matches") == 258111
    assert total(candidates.values(), "total") == 258113
    assert failures.keys() == staged.keys()
    assert ordered.keys() == {
        k for k, r in failures.items() if r["error"] == "Numerical or token mismatch"
    }
    for k, r in failures.items():
        assert staged[k]["opts"] == [a for a in r["opts"] if a != "--journal"]
        assert not staged[k]["passed"] and staged[k]["error"] == r["error"]
        if k in ordered:
            assert ordered[k]["passed"] and "--ordered" in ordered[k]["opts"]
            assert [a for a in ordered[k]["opts"] if a != "--ordered"] == r["opts"]
    rows = read("decode-controls")["rows"]
    assert len(rows) == len(failures)
    assert {(r["torch"], r["name"], r["seed"]) for r in rows} == failures.keys()
    for r in rows:
        args = failures[r["torch"], r["name"], r["seed"]]["opts"]
        assert r["auto"] and r["journal"]
        for option in ("capacity", "steps"):
            assert r[option] == int(args[args.index("--" + option) + 1])
        # --prompts replaces the requested random trials with the full prompt set.
        assert r["prompts"] == ("--prompts" in args)
        assert r["trials"] == (
            8 if r["prompts"] else int(args[args.index("--trials") + 1])
        )
        assert r["dtype"] == ("bfloat16" if "--dtype" in args else "float32")
        assert r["impl"] == args[args.index("--impl") + 1]
        assert r["weights"] == ("--weights" in args)
        assert r["oracle"] == ("--oracle" in args)
    changed = {k for k, r in failures.items() if r["matches"] != r["total"]}
    assert changed == {("2.14.0", "neo", 82218), ("2.9.1", "neo", 82398)}
    installed = read("wheel-pythia")["rows"]
    assert len(installed) == 4
    for mode in (False, True):
        samples = [r for r in installed if r["auto"] is mode]
        assert {(r["torch"], r["name"], r["seed"]) for r in samples} == changed
        assert matched(samples) == (1470 if mode else 1468, 1470)
        for r in samples:
            original = failures[r["torch"], r["name"], r["seed"]]
            assert r["passed"] == mode and r["total"] == original["total"]
            if mode:
                assert r["exact"] == r["replays"] and r["max_error"] == 0
            else:
                assert r["matched"] == original["matches"]
    print(
        "decoder sweep",
        len(candidates),
        "failures",
        len(failures),
        "ordered recoveries",
        len(ordered),
    )


def check_long_scores():
    lengths = [255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 1182]
    for name, repeats, native in (
        ("wide-streaming", 1, False),
        ("wide-native", 1, True),
        ("t5wide", 4, True),
    ):
        groups = read("wheel-" + name)
        assert len(groups) == 4
        assert {(g["software"]["torch"], g["peak"]) for g in groups} == {
            (v, peak) for v in BUILDS for peak in (False, True)
        }
        errors = []
        for g in groups:
            assert g["second"] != g["peak"] and g["seed"] == 648391
            assert g["native_scores"] == native and not g["compensated"]
            assert g["lengths"] == lengths and g["repeat"] == repeats
            assert [m["name"] for m in g["rows"]] == ["flanbase", "t5base"]
            for model in g["rows"]:
                assert model["passed"]
                assert [r["tokens"] for r in model["runs"]] == lengths * repeats
                for row in model["runs"]:
                    assert row["heads"] == 12 and row["batch"] == 1
                    assert len(row["errors"]) == len(g["order"])
                    errors.extend(e[0] for e in row["errors"])
        assert all(0 <= e < 5e-4 for e in errors)
        print(name, 80 * repeats, "maximum relative error", max(errors))


def check_installation():
    runs = read("tests")["runs"]
    assert len(runs) == 4
    for version, skipped in zip(BUILDS, (1, 36), strict=True):
        pair = [r for r in runs if r["torch"] == version]
        assert {r["source"] for r in pair} == {"checkout", "wheel"}
        assert pair[0]["skipped"] == pair[1]["skipped"]
        for r in pair:
            assert len(r["skipped"]) == skipped
            assert r["discovered"] == r["passed"] + skipped == 1023
    assert not set.intersection(*(set(r["skipped"]) for r in runs))
    boundary = read("wheel-seq")
    assert len({(g["software"]["torch"], g["model"]) for g in boundary}) == 8
    assert len(boundary) == 8 and total(boundary, "cached_exact") == 4608
    for g in boundary:
        assert g["live"] and g["capacity"] == 48 and g["dtype"] == "float32"
        assert len(g["rows"]) == 12
        assert all(
            r["steps"] == g["capacity"] and r["rejected"] == 2 for r in g["rows"]
        )
        assert matched(g["rows"]) == (1152, 1152)
    prompts = read("wheel-textgen")
    assert len(prompts) == 8
    assert len({(g["software"]["torch"], g["model"], g["dtype"]) for g in prompts}) == 8
    assert total(prompts, "cached_exact") == 1152
    for g in prompts:
        assert g["prompts"] and g["live"] and g["capacity"] == 24
        assert matched(g["rows"]) == (288, 288)
        assert [r["batch"] for r in g["rows"]] == [1, 2, 3] * 2
        for row in g["rows"]:
            assert row["rejected"] == 2 and row["steps"] == 24
            assert max(row["lengths"]) == row["source"]
            assert len(row["generated"]) == len(row["lengths"]) == row["batch"]
            assert row["generated"] == row["reference"]
            for seq in row["generated"]:
                assert 1 <= len(seq) <= 24 and 1 not in seq[:-1]
                assert len(seq) == 24 or seq[-1] == 1
    sequences = [s for g in prompts for r in g["rows"] for s in r["generated"]]
    assert len(sequences) == 96 and sum(map(len, sequences)) == 1136
    assert sum(s[-1] == 1 for s in sequences) == 84
    hybrids = read("wheel-hybrid")
    assert len(hybrids) == 12
    assert {(g["impl"], g["prompts"], g["dtype"]) for g in hybrids} == {
        (impl, prompts, dtype)
        for impl in ("eager", "sdpa")
        for prompts in (True, False)
        for dtype in ("float32", "float16", "bfloat16")
    }
    for g in hybrids:
        assert g["journal"] and g["live"] and g["steps"] == 96
        assert len(g["rows"]) == (8 if g["prompts"] else 4)
        if not g["prompts"]:
            assert max(r["prompt"] for r in g["rows"]) + g["steps"] == g["capacity"]
    rows = [r for g in hybrids for r in g["rows"]]
    assert matched(rows) == (9312, 9312) and total(rows, "exact") == 6984
    assert all(r["oracle_relative"] == 0 and r["rejected"] == 4 for r in rows)


def check_generation():
    for name, count in (
        ("auto", 92),
        ("additional", 6),
        ("live-held", 92),
        ("wheel-cached", 24),
        ("controls", None),
        ("live-check", None),
    ):
        data = read(name if name == "wheel-cached" else "decode-" + name)
        if count is not None:
            assert len(data["rows"]) == count
        for field, reported in data["totals"].items():
            assert sum(r.get(field, 0) for r in data["rows"]) == reported
        rows = [r.get("retry", r) for r in data["rows"]]
        if name == "wheel-cached":
            models = {r["name"] for r in rows}
            assert len(models) == 12
            assert {(r["name"], r["torch"]) for r in rows} == {
                (name, v) for name in models for v in BUILDS
            }
            assert all(
                r["passed"]
                and r["auto"]
                and r["live"]
                and r["prompts"]
                and r["weights"]
                and r["journal"]
                and r["trials"] == 8
                for r in rows
            )
            assert matched(rows) == (3264, 3264) and total(rows, "replays") == 3264
        assert rows and all(
            r["matched"] == r["total"] > 0
            and r["max_error"] == 0
            and r["exact"] == r["replays"] > 0
            and r["rejected"] == 3
            for r in rows
        )
        for r in rows:
            if not r["passed"]:
                assert r["oracle"] and r["oracle_matched"] == r["eager_oracle_matched"]
                assert r["oracle_error"] == r["eager_oracle_error"]
        print(
            name,
            "cached replays",
            total(rows, "replays"),
            "choices",
            matched(rows),
            "uncached misses",
            sum(not r["passed"] for r in rows),
        )
    hybrid = read("hybrid-live")
    assert len(hybrid) == 24 and all(r["passed"] for r in hybrid)
    rows = [r for model in hybrid for r in model["rows"]]
    assert matched(rows) == (4800, 4800) and total(rows, "exact") == 3600
    for precision in ("float32", "bfloat16"):
        for mode in ("", "live-"):
            groups = read("seq2seq-" + mode + precision)
            assert (
                len({(r["model"], r["software"]["torch"]) for r in groups})
                == len(groups)
                == 8
            )
            assert total(groups, "cached_exact") == 4608
            rows = [r for group in groups for r in group["rows"]]
            assert total(rows, "total") == 9216 and total(rows, "rejected") == 288
            if precision == "float32":
                assert matched(rows) == (9216, 9216)
            print("seq2seq", mode + precision, "uncached choices", matched(rows))


def main():
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    for version in BUILDS:
        check_compilers(version)
        check_replay(version)
        check_attention(version)
    for kind in ("ordered", "balanced"):
        runs = read(kind)
        assert total([r for r in runs if r["count"] == 36], "count") == 1728
        assert all(r["count"] == r["match"] and not r["misses"] for r in runs)
    check_generation()
    check_installation()
    check_long_scores()
    check_decoder_controls()
    print("Recorded counts agree. Known discrepancies remain in the reports.")


if __name__ == "__main__":
    main()
