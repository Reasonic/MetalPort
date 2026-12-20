"""Audit the U17 retry ledger, both machine layouts and the retained pass set."""

import argparse
from collections import Counter
import json
from pathlib import Path

from benchmarks.compatibility.fetch import digest
from .sm89_gaps import BASE, FAULTS, FIRST, plan
from .verify import runtime
from .verify_binary import verify

FOLDER = BASE.parents[1] / "sm89"
VERSIONS = ("2.9.1", "2.14.0")


def load(label, version):
    d = json.loads((FOLDER / f"{label}-{version}.json").read_bytes())
    assert d["software"]["torch"] == version
    return d


def entries(report):
    return {
        (r["panel"], r["id"]): r for batch in report["rounds"] for r in batch["rows"]
    }


def audit(version, sha, root=None):
    binary = load("sm89", version)
    order = load("order", version)
    ledger = load("gaps", version)
    for item in (binary, order, ledger):
        runtime(item, sha)
    assert binary["seed"] == 984173 and order["repeat"] == 256
    totals = verify(binary, root, atomic_order=order)
    assert totals["cubin"] == 183
    old = entries(json.loads(BASE.read_bytes()))
    current = entries(binary)
    assert len(current) == 400 and old.keys() == current.keys()
    for key, entry in current.items():
        assert (
            entry["sha256"] == old[key]["sha256"]
            and entry["entry"] == old[key]["entry"]
        )
        for result in entry["results"].values():
            if "rejected" not in result:
                assert result["max_abs"] <= 3e-5

    def passes(group):
        return {k for k, r in group.items() if "rejected" not in r["results"]["cubin"]}

    before, now = passes(old), passes(current)
    assert len(before) == 127 and before < now
    assert ledger["baseline"] == digest(BASE.read_bytes()) and ledger["seed"] == 528143
    by_key = {}
    stages = Counter()
    offsets = first = guards = 0
    assert len(ledger["rounds"]) == 200
    for n, (batch, targets) in enumerate(zip(ledger["rounds"], plan(), strict=True), 1):
        assert batch["number"] == n
        for result, prior in zip(batch["rows"], targets, strict=True):
            key = result["panel"], result["id"]
            assert (
                key not in by_key
                and old[key] == prior
                and prior["entry"] == result["entry"]
            )
            assert result["before"] == prior["results"]["cubin"]["rejected"]
            assert (result["before"] == FIRST) == (n <= 117)
            runs = current[key]["results"]
            stage = result["stage"]
            stages[stage] += 1
            assert stage in ("loader", "translation", "metal")
            if stage == "loader":
                assert n > 117
            else:
                assert (
                    0 < result["entry_bytes"] <= 32768
                    and result["entry_bytes"] % 16 == 0
                )
                assert 0 <= result["helpers"] <= 9
            if stage == "metal":
                assert key in now - before
                assert result["cubin"] == result["machine_only"]
                fresh = result["cubin"]
                assert 1 <= result["rejected_offsets"] <= 8
                offsets += result["rejected_offsets"]
                first += n <= 117
                guards += fresh["guards"]
            else:
                assert key not in now and result["reason"] == runs["cubin"]["rejected"]
                fresh = result["ptx_control"]
            assert fresh["launches"] == runs["plain.fatbin"]["launches"]
            assert fresh["guards"] > 0 and 0 <= fresh["max_abs"] <= 3e-5
            by_key[key] = (stage, result.get("reason"))
    assert by_key.keys() == old.keys() - before
    assert stages == {"loader": 36, "translation": 181, "metal": 56}
    assert (first, offsets, guards) == (16, 118, 128)
    expected = [
        dict(panel=p, id=i, layout=layout, unchanged=count)
        for (p, i, _, _), count in zip(FAULTS, (3, 2, 2, 2, 3), strict=True)
        for layout in ("cubin", "native.fatbin")
    ]
    assert ledger["faults"] == expected and all(
        (p, i) in now - before for p, i, _, _ in FAULTS
    )
    print(
        version,
        "retained",
        len(before),
        "new",
        len(now - before),
        "priority",
        first,
        "of 117",
        totals,
    )
    return by_key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Also rehash cached binaries")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    sha = runtime(load("sm89", VERSIONS[0]))
    left, right = [audit(v, sha, args.root) for v in VERSIONS]
    assert left == right
