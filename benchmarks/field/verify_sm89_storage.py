"""Recheck the SM89 storage reports offline, optionally rehashing every input."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .binary import FORMATS, SM89_STORAGE
from .sm89_replay import inventory, OLD_LOADER_ERRORS
from .sm89_storage import PAIRS, SEED, FIELD_SEED
from .sm89_voxels import LENGTHS
from .verify import runtime
from .verify_binary import verify
from .verify_sm89_gaps import VERSIONS, entries
from .verify_sm89_helpers import REPORTS as BASE, check_sites

REPORTS = BASE.parent / "sm89-storage"
MACHINE = FORMATS[3:]


def check_edges(edges, probes, now):
    # Site order and continuation addresses must match the ordinary probes.
    pcs = {
        (r["panel"], r["id"]): [s["continuation"] for s in r["sites"]] for r in probes
    }
    pending = {(p, i, s) for p, i in pcs for s in MACHINE}
    assert edges["seed"] == FIELD_SEED
    assert edges["rollback"] == [
        [100, s, "uninitialized lane", "device assertion"] for s in MACHINE
    ]
    for row in edges["rows"]:
        p, i, layout = row["panel"], row["id"], row["layout"]
        pending.remove((p, i, layout))
        assert row["sha256"] == now[p, i]["sha256"][layout]
        count = {109: 1, 118: 4, 189: 6, 197: 1}[i]
        assert len(row["runs"]) == count
        for j, result in enumerate(row["runs"]):
            assert result["launches"] == result["guards"] == 1
            limit = 2**-128 if i == 118 and j == 0 else 0
            assert 0 <= result["max_abs"] <= limit
        assert [s["continuation"] for s in row["sites"]] == pcs[p, i]
        for site in row["sites"]:
            outcomes = site["taken"]
            assert len(outcomes) == count and all(type(x) is bool for x in outcomes)
            assert any(outcomes)
    assert not pending


def check_replay(stress, gained, now):
    assert (
        stress["seed"] == SEED
        and stress["pairs"] == PAIRS
        and stress["field_seed"] == FIELD_SEED
    )
    assert stress["corruptions"] == {
        "oversized shared": 10,
        "wrong shared owner": 10,
        "unknown relocation": 7,
        "invalid assertion continuation": 33,
        "invalid assertion target": 33,
        "overlapping literal bank": 17,
    }
    assert stress["rollback"] == [
        [6, s, "short shared", "out of bounds"] for s in MACHINE
    ] + [
        [160, s, "block " + axis, "device assertion"] for s in MACHINE for axis in "yz"
    ]
    pending = {(p, i, layout) for p, i in gained for layout in MACHINE}
    launches = guards = 0
    maximum = 0
    for row in stress["results"]:
        p, i, layout = row["panel"], row["id"], row["layout"]
        pending.remove((p, i, layout))
        extra = [187] if (p, i) == ("primary", 109) else []
        assert row.get("supplemented", []) == extra
        original = now[p, i]["results"][layout]
        assert row["launches"] == PAIRS * original["launches"] + len(extra)
        assert type(row["guards"]) is int and row["guards"] >= PAIRS
        assert 0 <= row["max_abs"] <= 3e-5
        launches += row["launches"]
        guards += row["guards"]
        maximum = max(maximum, row["max_abs"])
    assert not pending and (launches, guards) == (71426, 83534)
    return launches, guards, maximum


def check_coverage(before, now, gained):
    # Compare identities as well as totals. A new pass cannot compensate
    # for a lost entry, even when both entries have the same launch count.
    assert before.keys() == now.keys() and len(now) == 400
    old = {k for k in before if "rejected" not in before[k]["results"]["cubin"]}
    assert len(old) == 303 and len(gained) == 91 and old.isdisjoint(gained)
    loaders = {
        k
        for k in before
        if before[k]["results"]["cubin"].get("rejected") in OLD_LOADER_ERRORS
    }
    assert len(loaders) == 36 and len(loaders & gained) == 33
    for layout in MACHINE:
        passed = {k for k in now if "rejected" not in now[k]["results"][layout]}
        assert passed == old | gained
    return old


def check_wheel(wheel, control, full, root):
    assert wheel["software"] == control["software"] == full["software"]
    assert wheel["seed"] == control["seed"] == 873512
    assert control["repeat"] >= 4096 and set(control["sha256"]) == set(FORMATS)
    # Only the PTX layouts disagree in the fresh-input wheel run.
    # Use the existing PTX-only control for them. Keep strict equality on
    # machine layouts and independently check their observed error ranges.
    ptx_only = dict(
        control,
        sha256={k: control["sha256"][k] for k in FORMATS[:3]},
        rows=[r for r in control["rows"] if r["layout"] not in MACHINE],
    )
    totals = verify(wheel, root, atomic_order=ptx_only)
    current = entries(wheel)["primary", 150]
    assert len(control["rows"]) == 20
    for layout in MACHINE:
        assert control["sha256"][layout] == current["sha256"][layout]
        rows = [r for r in control["rows"] if r["layout"] == layout]
        assert sorted(r["trial"] for r in rows) == list(range(4))
        maximum = current["results"][layout]["max_abs"]
        for r in rows:
            assert r["forward"] is bool(r["trial"] % 2)
            hist = r["histogram"]
            assert len(hist) == len(dict(hist))
            assert all(0 <= x <= 3e-5 and type(n) is int and n > 0 for x, n in hist)
            assert sum(n for _, n in hist) == control["repeat"]
            assert min(dict(hist)) <= maximum
        assert any(maximum in dict(r["histogram"]) for r in rows)
    print(
        "Wheel control layouts with varying errors",
        sum(len(r["histogram"]) > 1 for r in control["rows"]),
    )
    baseline, current = entries(full), entries(wheel)
    assert current.keys() == baseline.keys()
    for key, row in current.items():
        assert row["sha256"] == baseline[key]["sha256"]
        for layout, result in row["results"].items():
            other = baseline[key]["results"][layout]
            assert result.get("rejected") == other.get("rejected")
            if "max_abs" in result:
                assert 0 <= result["max_abs"] <= 3e-5
    return totals


def audit(version, root=None, folder=REPORTS):
    def load(name, directory=folder):
        return json.loads((directory / f"{name}-{version}.json").read_bytes())

    full, order, loops, stress, edges, voxels = map(
        load,
        (
            "binary",
            "binary_order",
            "sm89_loops",
            "sm89_storage",
            "sm89_storage_edges",
            "sm89_voxels",
        ),
    )
    for report in (full, order, loops, stress, edges, voxels):
        assert (
            report["software"] == full["software"]
            and report["software"]["torch"] == version
        )
        runtime(report)
    assert order["repeat"] >= 4096 and set(order["sha256"]) == set(FORMATS)
    totals = verify(full, root, atomic_order=order)
    assert totals["launches"] == 4006 and totals["guards"] == 4611
    wheel = check_wheel(load("wheel_binary"), load("wheel_order"), full, root)
    print(version, "wheel", wheel)
    previous = load("sm89_loops", BASE)
    assert all(loops[k] == previous[k] for k in ("seed", "sha256", "rounds"))
    historical = load("binary", BASE)
    assert full["seed"] == historical["seed"] == FIELD_SEED
    before, now = entries(historical), entries(full)
    gained = {(p, i) for p, ids in SM89_STORAGE.items() for i in ids}
    old = check_coverage(before, now, gained)
    census = stress["inventory"]
    assert [(p, i) for p, i, *_ in census] == sorted(now)
    assert Counter(r[2] for r in census) == {"pass": 394, "translation": 6}
    for p, i, status, bodies, calls in census:
        key = p, i
        row = now[key]
        assert (
            row["entry"] == before[key]["entry"]
            and row["sha256"] == before[key]["sha256"]
        )
        assert (status == "pass") == (key in old or key in gained)
        assert type(calls) is type(bodies) is int and calls >= bodies >= 0
        assert bool(calls) == bool(bodies)
        for layout, result in row["results"].items():
            if layout in MACHINE:
                assert ("rejected" not in result) == (status == "pass")
            if "rejected" not in result:
                assert 0 <= result["max_abs"] <= 3e-5
    if root:
        assert census == [[*key, *rest] for key, *rest in inventory(root, before, now)]
    assert sum(bool(r[3]) for r in census) == 78
    assert sum(bool(r[3]) and r[2] == "pass" for r in census) == 75
    assert sum(r[3] for r in census) == 108 and sum(r[4] for r in census) == 259
    errors = [now[k]["results"]["cubin"]["max_abs"] for k in gained]
    assert errors.count(0) == 72 and max(errors) <= 2**-19
    expected = {(p, i): n for p, i, _, b, n in census if (p, i) in gained and b}
    assert len(expected) == 4 and sum(expected.values()) == 8
    assert check_sites(stress["probes"], expected, now, root) == (0, 0)
    check_edges(edges, stress["probes"], now)
    assert set(voxels["results"]) == set(MACHINE)
    for layout, result in voxels["results"].items():
        assert result["sha256"] == now["primary", 172]["sha256"][layout]
        assert len(result["rows"]) == 34
        assert result["rows"] == [
            dict(width=w, capacity=n, launches=1, guards=4, max_abs=0)
            for w in (4, 5)
            for n in LENGTHS
        ]
    replay = check_replay(stress, gained, now)
    print(version, totals, "replay", replay, "targeted returns 8/8")
    return (
        runtime(full),
        census,
        stress["probes"],
        edges["rows"],
        [
            (r["panel"], r["id"], r["layout"], r["launches"], r["guards"])
            for r in stress["results"]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Rehash fixtures and check function metadata"
    )
    parser.add_argument(
        "--reports", type=Path, default=REPORTS, help="Directory of paired reports"
    )
    args = parser.parse_args()
    assert __debug__
    first, second = (audit(version, args.root, args.reports) for version in VERSIONS)
    assert first == second
