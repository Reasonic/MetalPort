"""Audit the published field results offline, optionally rehashing all source files."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from benchmarks.compatibility.fetch import digest
from benchmarks.field.corpus import CACHE, LOCK, RESERVE, cases, clean, source
from benchmarks.field.freeze import freeze
from benchmarks.field.nvrtc import TYPES
from benchmarks.field.templates import pool

ROOT = Path("evidence/field")


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def verify_selection():
    selection = read("selection")
    primary, reserve = cases(), cases(True)
    eligible = primary + reserve + selection["eligible_remainder"]
    assert len(eligible) == 403 and selection["pool_count"] == 1072
    prior = set(selection["exclusions"])
    assert len(prior) == 1015
    assert not prior.intersection(row["body"] for row in eligible)
    ranked = freeze(
        eligible,
        [
            dict(id=i, compiled=True, ptx=True, program=row["program"])
            for i, row in enumerate(eligible)
        ],
    )
    assert ranked == (primary, reserve)
    assert len({r["repo"] for r in primary}) == 16
    assert len({r["url"] for r in primary}) == 82
    return primary, reserve


def entry_name(r):
    return r["name"] + ("<" + ",".join(r["types"]) + ">" if r["types"] else "")


def oracle(record, expected, manifest, rehash):
    assert record["executed"] is False and record["manifest"] == manifest
    assert record["nvrtc"] == "12.6.77"
    for i, (s, r) in enumerate(zip(expected, record["rows"], strict=True)):
        assert r["id"] == i and r["arch"] == 89 and r["entry"] == entry_name(s)
        assert r["program"] == s["program"]
        if rehash:
            text = source(s)
            data = (CACHE / "blobs" / s["blob"]).read_bytes().decode()
            body = clean(data[s["start"] : s["end"]]).split("{", 1)[-1]
            assert digest(re.sub(r"\s+", "", body)) == s["body"]
            assert digest(TYPES + text) == r["source"]
        if r["compiled"]:
            assert re.fullmatch("[a-f0-9]{64}", r["ptx"])
        else:
            assert manifest is None and r["errors"]


def runtime(record, expected=None):
    assert record["implicit_fallback"] is False
    sha = record["software"]["runtime_sha256"]
    assert re.fullmatch("[a-f0-9]{64}", sha)
    if expected is not None:
        assert sha == expected
    return sha


def builds(name, panel, manifest, passes, sha=None):
    data = read(name)
    assert data["manifest"] == manifest
    assert data["compiled"] == passes == sum(row["compiled"] for row in data["rows"])
    for i, (s, r) in enumerate(zip(panel, data["rows"], strict=True)):
        assert r["id"] == i and all(s[k] == r[k] for k in ("repo", "name", "program"))
        if r["compiled"]:
            assert min(r["blocks"], r["instructions"]) > 0
        else:
            assert r["reason"]
    return runtime(data, sha)


def launches(name, manifest, cupy, sha, *, root=ROOT):
    data = json.loads((root / (name + ".json")).read_bytes())
    runtime(data, sha)
    assert data["manifest"] == manifest and data["cupy"] is cupy
    expected = Counter((i, j) for i in range(200) for j in range(2))
    actual = Counter()
    negative = []
    for r in data["rows"]:
        assert r["passed"] is True
        if r.get("negative"):
            assert "shared-memory hazard" in r["reason"]
            negative.append((r["id"], r["variant"]))
        else:
            assert math.isfinite(r["error"]) and r["error"] >= 0 and r["outputs"]
            assert min(r["grid"] + r["block"]) > 0
            actual[r["id"], r["variant"]] += 1
    for j in range(2):
        if manifest == LOCK:
            expected[150, j] += 1
        else:
            expected[58, j] += 2
    assert actual == expected
    assert negative == ([(159, 0), (159, 1)] if manifest == LOCK else [])
    return data["seed"], data["rows"]


def templates(sha, rehash):
    nv = read("nv-types")
    samples = list(pool())
    assert len(samples) == 548
    oracle(nv, (s for _, _, s in samples), None, rehash)
    accepted = [
        (r, i, v)
        for (r, i, _), v in zip(samples, nv["rows"], strict=True)
        if v["compiled"]
    ]
    for file, count in [("types-before", 444), ("types", 518)]:
        result = read(file)
        runtime(result, sha if count == 518 else None)
        assert result["panels"] == [LOCK, RESERVE]
        assert result["nvrtc"] == len(accepted) == 518
        assert sum(row["compiled"] for row in result["rows"]) == count
        for (reserve, i, v), r in zip(accepted, result["rows"], strict=True):
            assert (r["reserve"], r["id"], r["entry"], r["ptx"]) == (
                reserve,
                i,
                v["entry"],
                v["ptx"],
            )


def triton(old, sha, rehash):
    from benchmarks.field.reductions import LOCKS, PRELUDE, export_name, references

    schedules = [
        ("per1", 1, 1, 159),
        ("per4", 4, 4, 136),
        ("per8", 8, 2, None),
        ("per16", 16, 4, None),
        ("w8", 4, 8, None),
        ("w16", 1, 16, None),
        ("w32", 8, 32, None),
        ("reserve", 4, 4, 28),
        ("loop32", 1, 1, 0),
        ("loop64", 1, 2, None),
        ("loop128", 1, 4, 0),
        ("loop256", 1, 8, 0),
    ]
    all_bodies = [p["body"] for name in LOCKS for p in references(name)]
    assert len(set(all_bodies)) == len(all_bodies) == 324
    for name, block, warps, base in schedules:
        suite = (
            "loops"
            if name.startswith("loop")
            else "reserve-reductions"
            if name == "reserve"
            else "reductions"
        )
        rblock = int(name[4:]) if suite == "loops" else None
        pins = references(suite)
        report = read(name)
        runtime(report, sha)
        assert report["manifest"] == LOCKS[suite]
        assert (report["block"], report["warps"], report.get("rblock")) == (
            block,
            warps,
            rblock,
        )
        assert report["seed"] == (511000 if suite == "reductions" else 517000)
        assert report["count"] == (3 if suite == "reductions" else 2)
        for i, (pin, row) in enumerate(zip(pins, report["rows"], strict=True)):
            assert row["id"] == i and all(row[k] == pin[k] for k in ("digest", "name"))
            assert "failure" not in row and row["passed"] == report["count"]
            assert math.isfinite(row["max_abs"]) and row["max_abs"] >= 0
        if base is not None:
            prior = read(name + "-before")
            runtime(prior, old)
            assert all(
                prior.get(k) == report.get(k)
                for k in ("seed", "manifest", "block", "warps", "rblock")
            )
            assert prior["count"] == 1
            assert sum("failure" not in row for row in prior["rows"]) == base
            for row, before in zip(report["rows"], prior["rows"], strict=True):
                assert all(
                    row[k] == before[k] for k in ("id", "llvm", "name", "digest")
                )
                assert before["passed"] == int("failure" not in before)
        if rehash:
            exports = json.loads(export_name(suite, block, warps, rblock).read_bytes())
            source = json.loads((CACHE / (suite + ".json")).read_bytes())
            for row, item, kernel in zip(report["rows"], exports, source, strict=True):
                assert (
                    digest(PRELUDE + kernel["src"]) == item["digest"] == row["digest"]
                )
                assert digest(item["llvm"]) == row["llvm"]


def wrappers(old, sha):
    from benchmarks.cupy.run import LOCK as CUPY
    from benchmarks.frontier.fetch import CUDA

    for name, want, count in [
        ("extensions-before", old, 185),
        ("extensions", sha, 200),
    ]:
        report = read(name)
        runtime(report, want)
        assert report["manifest"] == CUDA and report["suite"] == "U03"
        assert (
            report["seed"] == 410000 and report["samples"] == 2 and report["extended"]
        )
        assert report["only"] is None and not report.get("rectangular")
        assert len(report["passes"]) == count and len(report["failures"]) == 200 - count
        assert not report["nonfinite_references"]
        for i in range(200):
            assert (
                report["passes"].get(str(i), 0) + report["failures"].get(str(i), 0) == 2
            )
    edges = read("extension-edges")
    runtime(edges, sha)
    assert edges["manifest"] == CUDA and [v["id"] for v in edges["rows"]] == [
        29,
        59,
        42,
        80,
    ]
    for row in edges["rows"][:2]:
        assert row["rejected"] and row["reason"]
    for row in edges["rows"][2:]:
        assert row["source_max_abs"] < 3e-5 < row["operator_max_abs"]
    callers = read("callers")
    runtime(callers, sha)
    assert callers["manifest"] == CUPY and len(callers["rows"]) == 5
    for v in callers["rows"].values():
        assert v["count"] == callers["count"] == 120 and "failure" not in v
        assert math.isfinite(v["max_abs"])
    prior, after = read("imports-before"), read("imports")
    for r, want in [(prior, old), (after, sha)]:
        assert (
            r["manifest"] == CUPY
            and r["software"]["runtime_sha256"] == want
            and not r["executed"]
        )
        assert len(r["rows"]) == 169
    for left, right in zip(prior["rows"], after["rows"], strict=True):
        assert left["file"] == right["file"]
        assert not left["adapted"] or right["adapted"]


def negative(sha):
    for name, cupy in [("guard-native", False), ("guard-cupy", True)]:
        d = read(name)
        runtime(d, sha)
        assert (
            d["panels"] == [LOCK, RESERVE] and d["cupy"] is cupy and d["seed"] == 850100
        )
        assert len(d["rows"]) == 926
        assert {(v["reserve"], v["id"]) for v in d["rows"]} == {
            (r, i) for r in (False, True) for i in range(200)
        }
        for row in d["rows"]:
            assert "failure" not in row and row["kept"] >= 0
            assert "out of bounds" in row["reason"] or row["reason"] in (
                "Expected matching contiguous MPS inference buffers",
                "Expected aligned four-byte packets",
            )
    assert read("guard-native")["rows"] == read("guard-cupy")["rows"]
    alt = read("alternate")
    runtime(alt, sha)
    assert alt["manifest"] == LOCK and not alt["failed"] and len(alt["passed"]) == 17
    assert sum(alt["passed"].values()) == 9500
    for key, total in alt["passed"].items():
        assert total == (
            1000 if key in ("updateWeight<double>", "accUpdateWeight<double>") else 500
        )


def paired():
    data = read("attention-pairs")
    assert data["paired"] == sum(data["modes"].values()) == 41142
    for r, expected, precise in zip(
        data["runs"], (69, 68, 14, 0), (False, False, True, True), strict=True
    ):
        run = r["run"]
        runtime(run)
        assert run.get("precise_scores", False) is precise
        assert run["seed"] == 1351000 and run["samples"] >= 41142
        assert run["failed"] == len(r["failures"]) == expected
    assert all(x["changed"] > 0 for x in data["runs"][1]["failures"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    primary, reserve = verify_selection()
    oracle(read("nvrtc"), primary, LOCK, args.sources)
    oracle(read("nvrtc-reserve"), reserve, RESERVE, args.sources)
    old = builds("before", primary, LOCK, 177)
    builds("prior-reserve", reserve, RESERVE, 187, old)
    builds("blind", reserve, RESERVE, 192)
    sha = builds("main", primary, LOCK, 200)
    builds("held", reserve, RESERVE, 200, sha)
    assert sha != old
    for group, lock in [("primary", LOCK), ("reserve", RESERVE)]:
        a = launches(group + "-native", lock, False, sha)
        b = launches(group + "-cupy", lock, True, sha)
        assert a[0] == b[0]
        for left, right in zip(a[1], b[1], strict=True):
            assert {k: v for k, v in left.items() if k != "error"} == {
                k: v for k, v in right.items() if k != "error"
            }
    templates(sha, args.sources)
    triton(old, sha, args.sources)
    negative(sha)
    wrappers(old, sha)
    paired()
    from benchmarks.field import audit

    audit.discovery(args.sources)
    audit.specialized(sha)
    audit.models(sha)
    audit.regression(sha)
    audit.cache(sha)
    audit.development()
    new = audit.patched(sha)
    audit.sparse(sha, args.sources)
    audit.math_controls(new)
    audit.stress(sha, new)
    print(
        "Verified both 200-entry panels, 806 launches and two guards per API, 518 alternate builds."
    )


if __name__ == "__main__":
    main()
