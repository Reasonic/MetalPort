"""Audit SM89 device calls, return faults, differential tests and coverage."""

import argparse
from collections import Counter
import json
import struct

from metalport.compiler import sass
from pathlib import Path

from benchmarks.compatibility.fetch import digest
from .binary import FORMATS, SM89_BASELINE, STRIDE_CASES
from .sm89_calls import EDGES, LANES, SEED, WIDTHS, sources
from .sm89_paths import BLOCKS, unary_sources
from .sm89_replay import inventory, PAIRS, SEED as REPLAY_SEED
from .verify import runtime
from .verify_binary import verify
from .verify_sm89_gaps import entries, VERSIONS
from .verify_sm89_loops import REPORTS as BASE

REPORTS = BASE.parent / "sm89-calls"


def verify_arithmetic(calls, now, fixtures, *, seed=SEED):
    assert calls["seed"] == seed and calls["cases"] == 24576
    n = calls["cases"]
    assert calls["comparisons"] == dict(
        s64=2 * n * LANES, u64=2 * n * LANES, f32=(n + len(EDGES)) * LANES
    )
    assert calls["directed_fma"] == 3 * 512 * 256
    hashes = {}
    for name, text in sources():
        hashes[name + ".ptx"] = digest(text)
        binary = name + ".cubin"
        hashes[binary] = (
            digest((fixtures / binary).read_bytes())
            if fixtures
            else calls["sha256"][binary]
        )
        assert len(bytes.fromhex(hashes[binary])) == 32
    returned = set()
    for row in calls["returns"]:
        key = row["panel"], row["id"]
        assert key not in returned
        returned.add(key)
        assert row["return_faults"] == len(WIDTHS)
        assert row["bypass"] == dict(launches=1, guards=1, max_abs=0)
        assert row["layouts"] == {
            k: dict(launches=len(WIDTHS), guards=len(WIDTHS), max_abs=0)
            for k in FORMATS[3:]
        }
        for k in FORMATS[3:]:
            hashes[f"{key[0]}/{key[1]}.{k}"] = now[key]["sha256"][k]
    assert returned == {("primary", 183), ("reserve", 98), ("reserve", 115)}
    assert calls["sha256"] == hashes


def verify_paths(paths, now, census, fixtures, root=None):
    expected = {(p, i): n for p, i, s, b, n in census if b and s == "pass"}
    assert len(expected) == 49 and sum(expected.values()) == 115
    assert paths["seed"] == SEED and paths["field_seed"] == 984173
    reached = expanded = extra = 0
    regular_kernels = expanded_kernels = 0
    for row in paths["rows"]:
        key = row["panel"], row["id"]
        original = now[key]
        assert row["cubin"] == original["sha256"]["cubin"]
        count = expected.pop(key)
        assert len(row["probes"]) == count
        pcs = [r["continuation"] for r in row["probes"]]
        assert len(set(pcs)) == count and all(pc > 0 and pc % 16 == 0 for pc in pcs)
        assert pcs == sorted(pcs)
        if root:
            data = (root / key[0] / f"{key[1]}.cubin").read_bytes()
            _, _, code, _, _, bodies = sass._module(data)
            # Compare each reported continuation with the original instruction
            # address, independently of the inlined instruction numbering.
            assert pcs == [
                offset + 16
                for offset in range(0, len(code), 16)
                if (word := struct.unpack_from("<Q", code, offset)[0]) & 4095 == 0x944
                and offset + 16 + (word >> 32) in bodies
            ]
        n = original["results"]["cubin"]["launches"]
        special = row["extra_error"] is not None
        if special:
            assert row["extra_error"] == 0
            extra += 1
        for probe in row["probes"]:
            taken = probe["taken"]
            assert len(taken) == n + special and all(type(t) is bool for t in taken)
            reached += any(taken[:n])
            expanded += any(taken)
        regular_kernels += any(any(t["taken"][:n]) for t in row["probes"])
        expanded_kernels += any(any(t["taken"]) for t in row["probes"])
    assert (regular_kernels, expanded_kernels) == (4, 24)
    assert not expected and extra == 20
    assert (reached, expanded) == (9, 38)
    print("Reached returns", reached, "with extra cases", expanded)
    assert set(paths["unary"]) == {name for name, _ in unary_sources()}
    for name, src in unary_sources():
        row = paths["unary"][name]
        assert row["ptx"] == digest(src) and row["comparisons"] == LANES * BLOCKS
        assert len(bytes.fromhex(row["cubin"])) == 32
        if fixtures:
            assert digest((fixtures / (name + ".cubin")).read_bytes()) == row["cubin"]


def audit(version, root=None, fixtures=None):
    def load(name, folder=REPORTS):
        return json.loads((folder / f"{name}-{version}.json").read_bytes())

    full, order, loops, calls, replay = map(
        load, ("binary", "binary_order", "sm89_loops", "sm89_calls", "sm89_replay")
    )
    paths = load("sm89_paths")
    for report in (full, order, loops, calls, replay, paths):
        assert (
            report["software"] == full["software"]
            and report["software"]["torch"] == version
        )
        runtime(report)
    assert full["seed"] == 984173 and order["repeat"] >= 256
    totals = verify(full, root, atomic_order=order)
    old = load("binary", BASE)
    assert old["seed"] == full["seed"]
    prev, now = entries(old), entries(full)
    assert prev.keys() == now.keys() and len(now) == 400
    passed = set()
    before = set()
    for key, row in now.items():
        assert (
            row["sha256"] == prev[key]["sha256"] and row["entry"] == prev[key]["entry"]
        )
        if "rejected" not in prev[key]["results"]["cubin"]:
            before.add(key)
        results = row["results"]
        if key != ("primary", 150):
            assert results["cubin"] == results["native.fatbin"]
        if "rejected" not in results["cubin"]:
            passed.add(key)
        for result in results.values():
            if "rejected" not in result:
                assert 0 <= result["max_abs"] <= 3e-5
    assert before < passed and len(before) == 201 and len(passed) == 277
    added = passed - before
    assert Counter(p for p, _ in added) == {"primary": 44, "reserve": 32}
    errors = [now[key]["results"]["cubin"]["max_abs"] for key in added]
    assert errors.count(0) == 57 and max(errors) < 1.91e-6
    assert passed == {
        (p, i) for p in SM89_BASELINE for i in SM89_BASELINE[p] | STRIDE_CASES[p]
    }
    prior_loops = load("sm89_loops", BASE)
    for field in ("seed", "sha256", "rounds"):
        assert loops[field] == prior_loops[field]
    verify_arithmetic(calls, now, fixtures)
    census = replay["inventory"]
    assert len(census) == 400 and [(p, i) for p, i, *_ in census] == sorted(now)
    assert Counter(row[2] for row in census) == {
        "pass": 277,
        "loader": 36,
        "translation": 87,
    }
    if root:
        assert census == [
            [*key, *rest] for key, *rest in inventory(root, prev, now, historical=True)
        ]
    functions = set()
    for panel, i, status, bodies, sites in census:
        key = panel, i
        assert (status == "pass") == (key in passed)
        assert 0 <= bodies <= 9 and sites >= 0
        if bodies:
            functions.add(key)
            if key in passed:
                assert sites >= bodies
    assert (len(functions), len(functions & before), len(functions & passed)) == (
        71,
        13,
        49,
    )
    assert replay["seed"] == REPLAY_SEED and replay["pairs"] == PAIRS
    selected = (passed - before) | (functions & passed)
    assert len(selected) == 89
    expected = {(p, i, k) for p, i in selected for k in FORMATS[3:]}
    for row in replay["results"]:
        key = row["panel"], row["id"]
        k = row["layout"]
        expected.remove((*key, k))
        base = now[key]["results"][k]
        assert row["launches"] == PAIRS * base["launches"]
        assert row["guards"] >= PAIRS and 0 <= row["max_abs"] <= 3e-5
    assert not expected
    assert set(order["sha256"]) == set(FORMATS)
    assert sum(r["guards"] for r in replay["results"]) == 8930
    verify_paths(paths, now, census, fixtures, root)
    print(
        version,
        totals,
        "retained",
        len(before),
        "new",
        len(passed - before),
        "replays",
        sum(r["launches"] for r in replay["results"]),
    )
    return runtime(full), census, calls["sha256"], paths["rows"], paths["unary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        help="Rehash local field images and inspect the ELF function tables",
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        help="Rehash newly assembled division and remainder kernels",
    )
    args = parser.parse_args()
    assert __debug__
    first, second = (audit(version, args.root, args.fixtures) for version in VERSIONS)
    assert first == second
