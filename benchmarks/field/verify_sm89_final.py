"""Audit U17-B on both PyTorch builds. Optional --root rehashes the input files."""

import argparse
import json
from pathlib import Path

from .binary import FORMATS, SM89_FINAL
from .sm89_boundaries import WIDTHS
from .sm89_continuations import offsets
from .sm89_final import ALL_PAIRS, ALL_SEED, FIELD_SEED, PAIRS, SEED
from .sm89_replay import inventory
from . import sm89_precision
from .verify import runtime
from .verify_binary import verify
from .verify_sm89_calls import REPORTS as CALL_REPORTS, verify_arithmetic
from .verify_sm89_gaps import VERSIONS, entries
from .verify_sm89_helpers import check_sites
from .verify_sm89_storage import REPORTS as BASE

REPORTS = BASE.parent / "sm89-final"
MACHINE = FORMATS[3:]
GAINS = {(p, i) for p, ids in SM89_FINAL.items() for i in ids}


def valid_error(x, maximum=3e-5):
    assert type(x) in (float, int) and 0 <= x <= maximum


def check_all(rows, old):
    assert set(rows) == set(old) and len(rows) == 400
    gained = set()
    for key, row in rows.items():
        assert row["entry"] == old[key]["entry"] and row["sha256"] == old[key]["sha256"]
        for layout in FORMATS:
            result = row["results"][layout]
            assert set(result) == {"max_abs", "launches", "guards"}
            valid_error(result["max_abs"])
            if layout in MACHINE:
                prior = old[key]["results"][layout]
                assert ("rejected" in prior) == (key in GAINS)
                if "rejected" in prior:
                    gained.add(key)
    assert gained == GAINS and len(gained) == 6


def replay(report, now, selected, seed, pairs):
    assert report["seed"] == seed and report["pairs"] == pairs
    pending = {(p, i, s) for p, i in selected for s in MACHINE}
    launches = guards = 0
    largest = 0
    for row in report["results"]:
        key = (row["panel"], row["id"])
        suffix = row["layout"]
        pending.remove((*key, suffix))
        assert not row.get("supplemented")
        original = now[key]["results"][suffix]
        assert row["launches"] == pairs * original["launches"]
        assert type(row["guards"]) is int and row["guards"] >= pairs
        valid_error(row["max_abs"])
        largest = max(largest, row["max_abs"])
        launches += row["launches"]
        guards += row["guards"]
    assert not pending
    return launches, guards, largest


def check_boundaries(report, now, probes):
    assert report["rejected"] == [
        "frame size 0",
        "frame size 7",
        "frame size 4100",
        "inconsistent frame",
        "bad constant slot",
        "unaligned private read",
        "private store encoding",
        "CAS mode",
        "saved carry",
        "different parameter",
        "predicated high",
        "predicated low",
        "predicate carry",
        "table low shift",
        "table high shift",
        "table carry",
        "table high register",
    ]
    assert report["rollback"] == [
        ["different shared cell", "shared-memory hazard"],
        ["different low word", "device assertion"],
        ["private offset", "out of bounds"],
    ]
    remaining = {(p, i, s) for p, i in GAINS for s in (FORMATS if i == 55 else MACHINE)}
    pcs = {r["id"]: [s["continuation"] for s in r["sites"]] for r in probes}
    counts = {55: 42, 65: 44, 159: 44, 162: 113, 165: 76, 63: 15}
    precision = None
    total = 0
    for row in report["rows"]:
        p, i, s = row["panel"], row["id"], row["layout"]
        remaining.remove((p, i, s))
        assert row["sha256"] == now[p, i]["sha256"][s]
        result = row["shapes"]
        assert result["guards"] == result["launches"] == counts[i]
        valid_error(result["max_abs"])
        total += result["launches"]
        if i == 55:
            data = row["precision"]
            assert tuple(r["width"] for r in data) == WIDTHS
            assert precision is None or data == precision
            precision = data
            for r in data:
                valid_error(r["reduced_max_abs"], 1e-7)
                valid_error(r["max_abs"], 6.11e-5)
                assert type(r["outside"]) is int and 0 <= r["outside"] <= r["width"]
                if r["outside"]:
                    assert r["max_abs"] > 3e-5
            # Do not erase the high-level CPU discrepancies from this report.
            assert {r["width"]: r["outside"] for r in data if r["outside"]} == {
                128: 1,
                512: 2,
                513: 2,
                768: 4,
                1024: 2,
                2048: 6,
                4096: 12,
            }
        if i in (65, 159):
            assert row["extremes"] == dict(launches=3, guards=3, max_abs=0)
            assert row["sites"] == [
                dict(continuation=v, taken=[True] * 3) for v in pcs[i]
            ]
            total += 3
        if i == 63:
            assert row["short_member"] is True
    assert not remaining and total == 806
    return precision


def check_precision(report, now):
    assert report["seed"] == sm89_precision.SEED
    assert report["steps"] == sm89_precision.STEPS
    assert report["size"] == sm89_precision.SIZE
    assert report["ex2"] == {"control": 2586829, "compensated": 4}
    assert set(report["layouts"]) == set(FORMATS)
    reference = None
    for layout, row in report["layouts"].items():
        assert row["sha256"] == now["primary", 55]["sha256"][layout]
        rows = row["rows"]
        assert reference is None or reference == rows
        reference = rows
        assert tuple(r["width"] for r in rows) == sm89_precision.WIDTHS
        for kind, counts in (("control", (26030, 25539)), ("compensated", (9442, 0))):
            for column, n in zip(("pytorch", "reduced"), counts):
                assert sum(r[kind][column]["outside"] for r in rows) == n
                for r in rows:
                    detail = r[kind][column]
                    valid_error(detail["max_abs"], 6.11e-5 if n else 1e-7)
                    assert type(detail["outside"]) is int
                    assert 0 <= detail["outside"] <= r["width"] * report["steps"]
                    if detail["outside"]:
                        assert detail["max_abs"] > 3e-5
    return reference


def check_calls(report, now, census, root):
    expected = {(p, i): n for p, i, b, n in census if b}
    assert report["seed"] == FIELD_SEED
    ordinary = observed = forced = 0
    coverage = []
    for row in report["rows"]:
        key = row["panel"], row["id"]
        assert row["sha256"] == now[key]["sha256"]["cubin"]
        count = now[key]["results"]["cubin"]["launches"]
        assert row["ordinary"] == count
        inputs = len(row["errors"])
        assert inputs >= count
        for error in row["errors"]:
            valid_error(error)
        sites = row["sites"]
        assert len(sites) == expected.pop(key)
        pcs = [s["continuation"] for s in sites]
        assert sorted(set(pcs)) == pcs and all(x > 0 and x % 16 == 0 for x in pcs)
        if root:
            assert pcs == offsets((root / key[0] / f"{key[1]}.cubin").read_bytes())
        missing = []
        for site in sites:
            hit = site["taken"]
            assert len(hit) == inputs and all(type(v) is bool for v in hit)
            ordinary += any(hit[:count])
            observed += any(hit)
            if not any(hit):
                missing.append(site["continuation"])
        diagnostic = row["forced"]
        assert bool(missing) == (diagnostic is not None)
        if missing:
            assert len(diagnostic["errors"]) == inputs
            for error in diagnostic["errors"]:
                valid_error(error)
            assert [s["continuation"] for s in diagnostic["sites"]] == missing
            for probe in diagnostic["sites"]:
                hit = probe["taken"]
                assert len(hit) == inputs and all(type(v) is bool for v in hit)
                assert any(hit), (key, probe["continuation"])
                forced += 1
        coverage.append((key, sites, (diagnostic or {}).get("sites")))
    assert not expected and (ordinary, observed, forced) == (18, 82, 177)
    print(
        "Return sites on ordinary, extended and forced inputs",
        ordinary,
        observed,
        forced,
    )
    return coverage


def check_values(report, now, coverage):
    """Only count new input-driven returns, never add the same site twice."""
    assert report["seed"] == FIELD_SEED
    expected = {("primary", i) for i in (56, 122, 134, 180, 152, 197, 139)}
    expected.update(("reserve", i) for i in (149, 102, 71, 137))
    prior = {key: sites for key, sites, _ in coverage}
    driven = {
        (key, site["continuation"])
        for key, sites, _ in coverage
        for site in sites
        if any(site["taken"])
    }
    pending = {(key, layout) for key in expected for layout in MACHINE}
    checks = {}
    additional = set()
    for row in report["rows"]:
        key = (row["panel"], row["id"])
        suffix = row["layout"]
        pending.remove((key, suffix))
        assert row["sha256"] == now[key]["sha256"][suffix]
        count = 3 if key == ("reserve", 71) else 1
        assert row["errors"] == [0] * count
        assert checks.setdefault(key, row["sites"]) == row["sites"]
        for site, original in zip(row["sites"], prior[key], strict=True):
            assert site["continuation"] == original["continuation"]
            assert len(site["taken"]) == count and all(
                type(v) is bool for v in site["taken"]
            )
            if any(site["taken"]):
                additional.add((key, site["continuation"]))
    assert not pending
    print(
        "Additional input-driven returns",
        len(additional - driven),
        "total",
        len(driven | additional),
    )
    assert len(additional - driven) == 30 and len(driven | additional) == 112
    reached = driven | additional
    complete = partial = untouched = 0
    for key, sites in prior.items():
        hits = sum((key, s["continuation"]) in reached for s in sites)
        complete += hits == len(sites)
        partial += 0 < hits < len(sites)
        untouched += hits == 0
        if key in GAINS:
            assert hits == len(sites)
    assert (complete, partial, untouched) == (33, 13, 32)
    return sorted(reached)


def check_stable_order(data, order):
    """Require exact agreement when all repeated wheel measurements are stable."""
    runtime(order)
    assert order["seed"] == data["seed"] and order["software"] == data["software"]
    repeat = order["repeat"]
    assert type(repeat) is int and repeat >= 4096
    target = entries(data)["primary", 150]
    assert order["sha256"] == {s: target["sha256"][s] for s in FORMATS}
    expected = {(s, i) for s in FORMATS for i in range(4)}
    for row in order["rows"]:
        layout, trial = row["layout"], row["trial"]
        expected.remove((layout, trial))
        assert row["forward"] is bool(trial % 2)
        maximum = target["results"][layout]["max_abs"]
        valid_error(maximum)
        assert row["histogram"] == [[0.0 if row["forward"] else maximum, repeat]]
    assert not expected


def audit(version, root=None, folder=REPORTS):
    def load(name, directory=folder):
        return json.loads((directory / f"{name}-{version}.json").read_bytes())

    full = load("binary")
    old = load("binary", BASE)
    before = entries(old)
    assert full["software"]["torch"] == version
    assert full["seed"] == old["seed"] == FIELD_SEED
    assert (
        full["field_totals"]["launches"] == 4030
        and full["field_totals"]["guards"] == 4635
    )
    for data, order, seed in [
        (full, load("binary_order"), FIELD_SEED),
        (load("wheel_binary"), load("wheel_order"), 832110),
    ]:
        assert data["seed"] == order["seed"] == seed
        assert data["software"] == order["software"] == full["software"]
        assert order["repeat"] >= 4096 and set(order["sha256"]) == set(FORMATS)
        if seed == FIELD_SEED:
            totals = verify(data, root, atomic_order=order)
        else:
            # The fresh inputs had no varying maximum in 4,096 repetitions.
            # Do not use the exception for layout-dependent atomic ordering.
            totals = verify(data, root)
            check_stable_order(data, order)
        assert totals["launches"] == 4030 and totals["guards"] == 4635
        assert all(totals[k] == 400 for k in FORMATS)
        check_all(entries(data), before)
        print(version, seed, totals)
    now = entries(full)
    arithmetic = load("sm89_calls")
    assert arithmetic["software"] == full["software"]
    assert arithmetic["sha256"] == load("sm89_calls", CALL_REPORTS)["sha256"]
    runtime(arithmetic)
    verify_arithmetic(arithmetic, now, None, seed=731167)
    loops, stress, edges, calls = map(
        load, ("sm89_loops", "sm89_final", "sm89_boundaries", "sm89_continuations")
    )
    for report in (loops, stress, edges, calls):
        assert report["software"] == full["software"]
        runtime(report)
    previous = load("sm89_loops", BASE)
    assert all(loops[k] == previous[k] for k in ("seed", "sha256", "rounds"))
    census = stress["inventory"]
    historical = load("sm89_storage", BASE)["inventory"]
    assert census == [[p, i, b, n] for p, i, _, b, n in historical]
    assert [(p, i) for p, i, _, _ in census] == sorted(now)
    assert (
        sum(bool(b) for _, _, b, _ in census),
        sum(b for _, _, b, _ in census),
        sum(n for _, _, _, n in census),
    ) == (78, 108, 259)
    if root:
        assert census == [
            [*key, b, n]
            for key, status, b, n in inventory(root, before, now)
            if status == "pass"
        ]
    assert stress["field_seed"] == FIELD_SEED
    expected = {(p, i): n for p, i, b, n in census if b and (p, i) in GAINS}
    assert sum(expected.values()) == 7
    assert check_sites(stress["probes"], expected, now, root) == (1, 1)
    all_runs = replay(stress["all"], now, now, ALL_SEED, ALL_PAIRS)
    latest = replay(stress["gains"], now, GAINS, SEED, PAIRS)
    assert all_runs[:2] == (25792, 29714) and latest[:2] == (12288, 12288)
    print(version, "whole-field and six-kernel replays", all_runs, latest)
    precision = check_boundaries(edges, now, stress["probes"])
    sweep = load("sm89_precision")
    assert sweep["software"] == full["software"]
    runtime(sweep)
    check_precision(sweep, now)
    coverage = check_calls(calls, now, census, root)
    values = load("sm89_values")
    assert values["software"] == full["software"]
    runtime(values)
    driven = check_values(values, now, coverage)
    return runtime(full), census, coverage, precision, driven


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions are required")
    first, second = (audit(v, args.root, args.reports) for v in VERSIONS)
    assert first == second
