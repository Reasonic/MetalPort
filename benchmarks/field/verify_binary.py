"""Audit binary coverage and every batch offline. Optionally rehash local fixtures."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from benchmarks.compatibility.fetch import digest
from benchmarks.field.corpus import LOCK, RESERVE
from benchmarks.field.verify import read, runtime


def verify(data, root=None):
    runtime(data)
    assert data["manifests"] == [LOCK, RESERVE] and type(data["seed"]) is int
    assert len(data["rounds"]) == 50
    refs = {
        p: read(src)["rows"]
        for p, src in (("primary", "nvrtc"), ("reserve", "nvrtc-reserve"))
    }
    totals = Counter()
    ptx = ("plain.fatbin", "mixed.fatbin", "packed.fatbin")
    formats = (*ptx, "cubin", "native.fatbin")

    def check_hash(value, path):
        assert re.fullmatch("[0-9a-f]{64}", value)
        if root:
            assert digest((root / path).read_bytes()) == value

    for j, batch in enumerate(data["rounds"]):
        assert batch["number"] == j + 1 and len(batch["rows"]) == 8
        probe = batch["probe"]
        check_hash(probe["sha256"], f"probes/{j}.cubin")
        assert probe["corrupt_rejected"] == 2
        for result in [probe, probe["changed"]]:
            assert (result["launches"], result["guards"], result["max_abs"]) == (
                2,
                2,
                0,
            )
        for pos, row in enumerate(batch["rows"]):
            p = "primary" if pos < 4 else "reserve"
            i = 4 * j + pos % 4
            assert (row["panel"], row["id"], row["entry"]) == (
                p,
                i,
                refs[p][i]["entry"],
            )
            runs = row["results"]
            assert set(runs) == set(row["sha256"]) == set(formats)
            assert runs[ptx[0]] == runs[ptx[1]] == runs[ptx[2]]
            assert runs["cubin"] == runs["native.fatbin"]
            expected = {("primary", 150): 4, ("reserve", 58): 6}.get((p, i), 2)
            for suffix, result in runs.items():
                check_hash(row["sha256"][suffix], f"{p}/{i}.{suffix}")
                if "rejected" in result:
                    assert (
                        suffix not in ptx
                        and set(result) == {"rejected"}
                        and result["rejected"]
                    )
                    continue
                assert result["launches"] == expected and result["guards"] >= 1
                assert math.isfinite(result["max_abs"]) and result["max_abs"] >= 0
                totals[suffix] += 1
                totals["launches"] += expected
                totals["guards"] += result["guards"]
    assert all(totals[k] == 400 for k in ptx)
    assert totals["cubin"] == totals["native.fatbin"] >= 21
    assert dict(totals) == data["field_totals"]
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", type=Path, nargs="?", default=Path("evidence/field/binary.json")
    )
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    print(verify(json.loads(args.report.read_bytes()), args.root))
