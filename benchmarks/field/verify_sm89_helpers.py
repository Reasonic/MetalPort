"""Audit both SM89 builds and the remaining direct-call cohort offline."""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct

from metalport.compiler import sass
from .binary import FORMATS, SM89_FOLLOWUP
from .sm89_helpers import FIELD_SEED, selected
from .sm89_replay import inventory, SEED, PAIRS
from .verify import runtime
from .verify_binary import verify
from .verify_sm89_calls import REPORTS as BASE
from .verify_sm89_gaps import entries, VERSIONS

REPORTS = BASE.parent / "sm89-helpers"


def check_sites(probes, expected, now, root):
    pending = expected.copy()
    ordinary = expanded = 0
    for row in probes:
        key = row["panel"], row["id"]
        sites = row["sites"]
        assert pending.pop(key) == len(sites)
        pcs = [r["continuation"] for r in sites]
        assert sorted(set(pcs)) == pcs and all(pc > 0 and pc % 16 == 0 for pc in pcs)
        if root:
            data = (root / key[0] / f"{key[1]}.cubin").read_bytes()
            _, _, code, _, _, bodies = sass._module(data)
            assert pcs == [
                j + 16
                for j in range(0, len(code), 16)
                if (word := struct.unpack_from("<Q", code, j)[0]) & 4095 == 0x944
                and j + 16 + (word >> 32) in bodies
            ]
        count = now[key]["results"]["cubin"]["launches"]
        extra = key == ("primary", 194)
        for site in sites:
            taken = site["taken"]
            assert len(taken) == count + extra and all(type(v) is bool for v in taken)
            if extra:
                assert taken[-1] and not any(taken[:-1])
            ordinary += any(taken[:count])
            expanded += any(taken)
    assert not pending
    return ordinary, expanded


def audit(version, root=None):
    def load(name, folder=REPORTS):
        return json.loads((folder / f"{name}-{version}.json").read_bytes())

    full, order, loops, helpers, extra = map(
        load, ("binary", "binary_order", "sm89_loops", "sm89_helpers", "sm89_extra")
    )
    for report in (full, order, loops, helpers, extra):
        assert (
            report["software"] == full["software"]
            and report["software"]["torch"] == version
        )
        runtime(report)
    assert order["repeat"] >= 2048 and set(order["sha256"]) == set(FORMATS)
    totals = verify(full, root, atomic_order=order)
    historical = load("binary", BASE)
    assert full["seed"] == historical["seed"] == FIELD_SEED
    before, now = entries(historical), entries(full)
    assert before.keys() == now.keys() and len(now) == 400
    baseline = load("sm89_replay", BASE)["inventory"]
    assert [(p, i) for p, i, *_ in baseline] == sorted(now)
    gained = {(p, i) for p, ids in SM89_FOLLOWUP.items() for i in ids}
    census = []
    for p, i, prior, bodies, calls in baseline:
        key = p, i
        old, current = before[key], now[key]
        assert old["entry"] == current["entry"] and old["sha256"] == current["sha256"]
        assert (prior == "pass") == ("rejected" not in old["results"]["cubin"])
        if key in gained:
            assert prior == "translation"
        status = "pass" if key in gained else prior
        assert not bodies or status == "pass"
        census.append([p, i, status, bodies, calls])
        runs = current["results"]
        for suffix in FORMATS[3:]:
            assert (status == "pass") == ("rejected" not in runs[suffix])
        if key != ("primary", 150):
            assert runs["cubin"] == runs["native.fatbin"]
        for r in runs.values():
            if "rejected" not in r:
                assert 0 <= r["max_abs"] <= 3e-5
    assert Counter(row[2] for row in census) == {
        "pass": 303,
        "translation": 61,
        "loader": 36,
    }
    assert sum(bool(r[3]) for r in census) == 71
    if root:
        assert census == [
            [*key, *rest]
            for key, *rest in inventory(root, before, now, historical=True)
        ]
    errors = [now[k]["results"]["cubin"]["max_abs"] for k in gained]
    assert errors.count(0) == 13 and max(errors) <= 2**-21
    previous = load("sm89_loops", BASE)
    assert all(loops[k] == previous[k] for k in ("seed", "sha256", "rounds"))
    expected = selected(version)
    assert (
        len(expected) == 22
        and sum(expected.values()) == 129
        and expected.keys() < gained
    )
    coverage = check_sites(helpers["probes"], expected, now, root)
    assert coverage == (8, 9) and not extra["probes"]
    launches = guards = 0
    maximum = 0
    for report, keys in ((helpers, expected), (extra, gained - expected.keys())):
        assert (
            report["seed"] == SEED
            and report["field_seed"] == FIELD_SEED
            and report["pairs"] == PAIRS
        )
        remaining = {(p, i, s) for p, i in keys for s in FORMATS[3:]}
        for row in report["results"]:
            p, i, s = row["panel"], row["id"], row["layout"]
            remaining.remove((p, i, s))
            original = now[p, i]["results"][s]
            assert (
                row["launches"] == PAIRS * original["launches"]
                and row["guards"] >= PAIRS
            )
            assert 0 <= row["max_abs"] <= 3e-5
            launches += row["launches"]
            guards += row["guards"]
            maximum = max(maximum, row["max_abs"])
        assert not remaining
    assert (launches, guards) == (2080, 2480) and maximum <= 2**-18
    assert totals["launches"] == 3634 and totals["guards"] == 4177
    print(
        version, totals, "sites reached", coverage, "replay", launches, guards, maximum
    )
    return runtime(full), census, helpers["probes"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        help="Rehash local files and check every reported return address",
    )
    args = parser.parse_args()
    assert __debug__
    first, second = (audit(version, args.root) for version in VERSIONS)
    assert first == second
