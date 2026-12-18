"""Consistency checks for evidence beyond the two CUDA panels. No GPU required."""

import json
import math
from statistics import median

from benchmarks.field.corpus import LOCK, RESERVE, cases
from benchmarks.field.verify import ROOT, read, runtime


def specialized(sha):
    accepted = read("types")["rows"]
    assert len(accepted) == 518
    for name, count, size, seed in [
        ("integer", 2048, 81, 851000),
        ("double", 512, 274, 854000),
    ]:
        d = read(name)
        runtime(d, sha)
        integer = name == "integer"
        assert d["integer"] is integer and d["only"] is None
        assert (
            d["panels"] == [LOCK, RESERVE] and d["count"] == count and d["seed"] == seed
        )
        assert not d["failed"] and not d["details"]
        assert len(d["passed"]) == len(d["errors"]) == size
        assert set(d["passed"]) == set(d["errors"])
        expected = set()
        for h in (0, 1):
            for i, r in enumerate(cases(bool(h))):
                if not r["types"]:
                    continue
                spec = (
                    r["name"]
                    + "<"
                    + ",".join(["int" if integer else "double"] * len(r["types"]))
                    + ">"
                )
                if any(
                    v["reserve"] == bool(h)
                    and v["id"] == i
                    and v["entry"] == spec
                    and v["compiled"]
                    for v in accepted
                ):
                    expected.add(f"{h}/{i}")
        assert set(d["passed"]) <= expected
        if not integer:
            assert set(d["passed"]) == expected
        for k, n in d["passed"].items():
            assert n == count * (3 if k == "1/58" else 1)
            assert math.isfinite(d["errors"][k])
            if integer:
                assert d["errors"][k] == 0
    d = read("strides")
    runtime(d, sha)
    rows = read("selection")["eligible_remainder"]
    assert d["programs"] == [r["program"] for r in rows]
    assert d["seed"] == 866000 and d["count"] == 8100
    assert (
        set(d["passed"])
        == set(d["guards"])
        == {a + "/" + r["name"] for a in ("direct", "cupy") for r in rows}
    )
    assert set(d["passed"].values()) == {8100} and set(d["guards"].values()) == {1800}


def sparse(sha, rehash):
    from benchmarks.field.sparse import COMMON, TENSOR, records

    for suffix, total in (("", 23), ("-full", 29)):
        d = read("sparse" + suffix)
        runtime(d, sha)
        assert d["common_matrix"] == COMMON and d.get("tensor_ops") == (
            TENSOR if suffix else None
        )
        nv = read("nv-sparse" + suffix)
        assert nv["executed"] is False and nv["nvrtc"] == "12.6.77"
        assert len(d["rows"]) == len({r["id"] for r in d["rows"]}) == 29
        assert sum(r["compiled"] for r in d["rows"]) == total
        for i, (a, b) in enumerate(zip(d["rows"], nv["rows"], strict=True)):
            assert b["id"] == i and all(
                a[k] == b[k] for k in ("program", "compiled", "entry")
            )
            assert b.get("ptx") if a["compiled"] else b["errors"] and a["reason"]
        if rehash:
            inputs = records(full=bool(suffix))
            assert [r["pool_id"] for r in inputs] == [r["id"] for r in d["rows"]]
            # With the ABI inserted, verify the new program digest and the
            # original kernel slice independently from the declaration prefix.
            from benchmarks.compatibility.fetch import digest
            from benchmarks.field.corpus import source
            from benchmarks.field.nvrtc import TYPES

            for r, b in zip(inputs, nv["rows"], strict=True):
                assert digest(TYPES + source(r)) == b["source"]
    checks = read("sparse-checks")
    runtime(checks, sha)
    assert checks["seed"] == 3230000 and checks["count"] == 8192
    assert checks["common_matrix"] == COMMON and checks["tensor_ops"] == TENSOR
    assert (
        not checks["failed"] and not checks["details"] and len(checks["passed"]) == 58
    )
    for r in d["rows"]:
        for prefix in ("direct/", "cupy/"):
            key = prefix + str(r["id"])
            assert checks["passed"][key] == 8192 * (
                2 if r["id"] in (753, 781, 796, 798, 799, 808, 821, 845) else 1
            )
            assert math.isfinite(checks["max_abs"][key])


def models(sha):
    baseline = ROOT.parent / "restore"
    for name in ("generate", "m5"):
        old = json.loads((baseline / (name + ".json")).read_bytes())
        d = read(name)
        assert d["software"]["runtime_sha256"] == sha
        if name == "generate":
            assert d["checkpoint"] == old["checkpoint"]
            for path in ("reserve", "packed"):
                assert d[path] == old[path] and len(d[path]["generated"]) == 32
        else:
            for k in (
                "model",
                "settings",
                "runner_sha256",
                "video_sha256",
                "prompt_sha256",
                "recipe",
                "mlx",
                "fused_rotary",
            ):
                assert d["fastwan"][k] == old["fastwan"][k]
    for name, d in read("ranks").items():
        runtime(d, None if name in ("deep4", "deep2", "route4") else sha)
        assert (
            d["world"] == int(name[-1])
            and d["physical_gpus"] == 1
            and d["random_weights"]
        )
        assert d["token_batch_matches"] == d["batches"]
        assert d["collectives"]["rejected"] == 20
        if name.startswith("tie"):
            assert (
                d["batches"] == 1
                and len(d["failures"]) == 1
                and d["max_relative"] > 1e-4
            )
            assert d["failures"][0]["route_changes"][0]["layer"] == "layers.6.ffn.gate"
        else:
            assert d["batches"] == (280 if name == "route4" else 420)
            assert d["max_relative"] < 1e-4 and not d["failures"]
        if name.startswith(("direct", "soft")):
            assert d["parameters"] == 53806592
            assert d["collectives"]["valid"] == (
                32001 if name.startswith("direct") else 24001
            )


def regression(sha):
    d = read("validation")
    runtime(d, sha)
    assert len(d["checks"]) == 2 and all(
        s.startswith("Ran 767 tests in ") for s in d["checks"].values()
    )
    compat = read("compatibility")
    assert (
        compat["implicit_fallback"] is False
        and compat["runtime"] == d["compatibility_runtime"]
    )
    assert d["seed"] == compat["seed"] == 240033
    for k, count in dict(U01=100, U02=100, U03=50, U04=50, U07=100).items():
        suite = compat["suites"][k]
        assert len(suite["rows"]) == suite["passes"] == count and suite["met"]
        assert all(r["passed"] for r in suite["rows"])
    reg = read("regression")
    runtime(reg, sha)
    assert len(set(reg["source_wheel_match"])) == 7
    expected = dict(
        U01=200,
        U02=200,
        U03=200,
        U07=200,
        kernels=192,
        restored=199,
        repaired=200,
        caller=74,
        numerical=42,
        extra=12,
        hosts=48,
        context=4,
        wrappers=40,
    )
    for mode in ("source", "dynamic"):
        for group in ("models", "decoders"):
            expected[group + "-" + mode] = 20
        r = reg["results"][mode]
        assert r["prompts"] == 20 and r["collectives"] == 200
        assert all(
            r["peer_loss"][k]
            for k in ("recovered", "restored", "no_reuse", "untouched")
        )
    for k, n in expected.items():
        data = reg["results"][k]
        assert data["samples"] - len(data["rejected"]) == data["passed"] == n
    assert [r["id"] for r in reg["results"]["restored"]["rejected"]] == [5]


def cache(sha):
    controls = ("liveA", "liveB", "sourceA", "sourceB")
    for name in (
        *controls,
        "small-source",
        "small-live",
        *("retry-" + k for k in controls),
    ):
        d = read(name)
        repeat = name.startswith("retry-")
        runtime(d, runtime(read("fix")) if repeat else sha)
        small = name.startswith("small")
        assert d["source_only"] == ("source" in name) and d["seed"] == (
            2340393 if repeat else 1846000
        )
        assert d["panel_size"] == (24 if small else 400)
        rows = d["rows"]
        assert len(rows) == (22 if small or repeat else 8)
        assert median(row["seconds"] for row in rows[1:]) == d["median_warm_seconds"]
        for j, r in enumerate(rows):
            assert r["iteration"] == j and r["seconds"] > 0 and r["driver_bytes"] > 0
            if j:
                assert r["shader_misses"] == (
                    399 if not small and d["source_only"] else 0
                )


def development():
    d = read("development")
    for r in [
        d["cold"],
        d["warm"],
        d["extensions"],
        d["pointwise"],
        d["hold"],
        d["arrays"],
        d["fp64"],
        d["callers"],
        *d["persistent"],
        *d["loops"],
    ]:
        runtime(r)
        assert not r.get("failures") and not r.get("failed")
    assert sum(r["launches"] for r in d["persistent"]) == 512000
    assert sum(r["launches"] for r in d["loops"]) == 19296
    assert d["hold"]["launches"] == 5472
    assert d["extensions"]["launches"] == 300000
    assert d["fp64"]["values_per_op"] == 1310720000 and d["fp64"]["rejected"] == 6
    assert sum(d["arrays"]["totals"].values()) == 129000 and d["arrays"][
        "fp16_numpy_differences"
    ] == {"sum": 43}
    assert len(d["callers"]["rows"]) == 5 and all(
        s["count"] == 6000 for s in d["callers"]["rows"].values()
    )


def discovery(rehash):
    from benchmarks.compatibility.fetch import check
    from benchmarks.field.corpus import source
    from benchmarks.field.freeze import freeze
    from benchmarks.field.inventory import files, pool
    from benchmarks.field.nvrtc import TYPES

    selection = read("selection")
    result = json.loads(
        check((ROOT / "discovery.json").read_bytes(), selection["discovery_sha256"])
    )
    assert not result["executed"] and result["nvrtc"] == "12.6.77"
    rows = result["rows"]
    assert len(list(files())) == 904 and len(rows) == 1072
    assert sum(r["compiled"] for r in rows) == 403
    assert sum("status" in r for r in rows) == selection["no_result"] == 17
    assert sum("errors" in r for r in rows) == 652
    primary, reserve = cases(), cases(True)
    accepted = {r["program"]: r for r in rows if r["compiled"]}
    assert len(accepted) == 403
    assert {
        r["program"] for r in primary + reserve + selection["eligible_remainder"]
    } == set(accepted)
    differing_ptx = set()
    for key in ("nvrtc", "nvrtc-reserve"):
        for row in read(key)["rows"]:
            other = accepted[row["program"]]
            assert all(row[k] == other[k] for k in ("entry", "source"))
            if row["ptx"] != other["ptx"]:
                differing_ptx.add(row["entry"])
    # Keep both raw compiler digests. NVRTC's emitted PTX text changed
    # between discovery and standalone compilation for these three entries.
    assert differing_ptx == {
        "kMaxUnpooling<float>",
        "kAveragePoolingBackward<float>",
        "kMaxPoolingBackward<float>",
    }
    if rehash:
        candidates = list(pool(selection))
        check(json.dumps(candidates), selection["pool_sha256"])
        assert freeze(candidates, rows) == (primary, reserve)
        for r, b in zip(candidates, rows, strict=True):
            if "status" not in b:
                check(TYPES + source(r), b["source"])
                assert r["program"] == b["program"]


def patched(sha):
    d = read("fix")
    new = runtime(d)
    assert sha == "7d6752137b6e834461530b3103b4930fea20704423127d22027b7d14544d773a"
    assert new == "e5853082ea9a471cfd2390e8ed085429434c53606b5b4cd13d32b06cf7eb732d"
    assert d["compatibility_seed"] == 240033
    assert d["compatibility_runtime"] != read("compatibility")["runtime"]
    assert len(d["unit"]) == 2 and all(
        r.startswith("Ran 768 tests in ") for r in d["unit"].values()
    )
    assert len(d["comparison"]) == 25
    for k, n in dict(
        main=200, held=200, extensions=200, types=518, restored=200, caller=76, hosts=48
    ).items():
        assert d["comparison"][k]["elements"] == n
    for k, r in d["comparison"].items():
        for delta in r["error_changes"]:
            assert k in ("reserve-native", "reserve-cupy", "hosts")
            assert max(delta["before"], delta["after"]) < 3e-5
    for k, n in dict(double=5520, integer=5184, sparse=2960).items():
        assert d["supplemental"][k]["launches"] == n
    split = read("splits")
    runtime(split, new)
    assert split["limit"] is None and not split["failed"] and not split["details"]
    assert (
        split["manifest"] == RESERVE
        and split["entry"] == 66
        and split["seed"] == 4080000
    )
    size = 25 * 71 * 53 - 24 * 70 * 52
    assert split["passed"] == dict(both=size, left=size, right=size, guard=size - 71)
    for mode in ("source", "dynamic"):
        apps = d["applications"][mode]
        for group in ("models", "decoders"):
            assert len(apps[group]) == 20 and all(v["passed"] for v in apps[group])
        dist = apps["distributed"]
        assert (
            dist["prompts"] == 20
            and dist["collectives"] == 200
            and math.isfinite(dist["max_relative"])
        )
        assert len(dist["peer_loss"]) == 2 and all(
            v["recovered"] and v["untouched"] for v in dist["peer_loss"]
        )
    for mode in ("reserve", "packed"):
        assert d["applications"]["qwen-" + mode] == read("generate")[mode]
    current = read("recheck")
    assert current["software"]["runtime_sha256"] == new
    original = read("m5")["fastwan"]
    for field in (
        "settings",
        "video_sha256",
        "model",
        "runner_sha256",
        "prompt_sha256",
        "recipe",
    ):
        assert current["fastwan"][field] == original[field]
    replay = read("replay")
    runtime(replay, new)
    assert replay["passed"]
    for name, lock in (("primary", LOCK), ("reserve", RESERVE)):
        panel = replay["panels"][name]
        assert panel["manifest"] == lock and panel["counts"] == dict(
            build=200, direct=200, cupy=200
        )
    return new


def math_controls(sha):
    d = read("precision")
    runtime(d, sha)
    assert (
        d["seed"] == 4310000
        and d["batches"] == 20000
        and d["values_per_op"] == 20000 * 65536
    )
    assert d["rejected"] == 6 and len(d["worst_relative"]) == 7
    for op, err in d["worst_relative"].items():
        assert 0 <= err < (2e-14 if op == "pow" else 2e-15)
        if op in ("sqrt", "fabs"):
            assert err == 0
    d = read("arrays")
    runtime(d, sha)
    assert d["seed"] == 4340000 and d["count"] == 2800 and not d["failures"]
    assert sum(d["totals"].values()) == 51600


def stress(sha, patched_sha):
    d = read("stress")
    for key, r in d.items():
        runtime(r, patched_sha if key in ("cupy", "wide") else sha)
        if key != "prior":
            assert not r.get("failed") and not r.get("failures")
    for key in ("direct", "cupy", "prior"):
        r = d[key]
        assert (
            r["panels"] == [LOCK, RESERVE]
            and r["both"]
            and r["cupy"] == (key != "direct")
        )
        assert r["seed"] == 2340000 and r["launches"] == r["count"] * 403
    assert d["direct"]["count"] == 2400 and d["cupy"]["count"] >= d["prior"]["count"]
    assert d["cupy"]["count"] == 2400 and d["prior"]["count"] == 2283
    bad = d["prior"]["failures"]
    assert len(bad) == len({r["seed"] for r in bad}) == 34
    assert d["prior"]["failed"] == {"reserve/66": len(bad)} and bad
    for row in bad:
        assert row["key"] == "reserve/66" and row["shape"][1] == 1
        assert 0 <= row["seed"] - 2340000 < d["prior"]["count"]
        assert "Pointer can cross allocations" in row["error"]
    ext = d["wrappers"]
    assert (
        ext["suite"] == "U03"
        and ext["samples"] == 3200
        and ext["launches"] == 3200 * 201
    )
    assert (
        ext["secondary"] == {"36": 3200}
        and ext["rectangular"]
        and ext["seed"] == 980000
    )
    point = d["pointwise"]
    assert point["samples"] == 2400 and point["nonfinite_references"] == 24220
    assert (
        point["suite"] == "U02"
        and point["launches"] == 200 * point["samples"]
        and point["seed"] == 990000
    )
    assert d["loop64"]["launches"] == 320 * 67 and d["loop64"]["rblock"] == 64
    wide = d["wide"]
    assert wide["samples"] == 10000
    assert wide["wide"] and wide["precise_scores"] and wide["seed"] == 4700000
    assert wide["samples"] == sum(wide["lengths"].values()) and not wide["decode"]
    a = d["attention"]
    assert a["samples"] == 27925 and a["lengths"]["32767"] == 7008
    assert a["seed"] == 2750000 and a["precise_scores"] and a["decode"]
    assert (
        sum(a["lengths"].values()) == a["samples"]
        and max(map(int, a["lengths"])) == 32767
    )
