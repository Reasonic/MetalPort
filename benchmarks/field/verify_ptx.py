"""Check the M5 PTX replay against the original NVRTC hash ledger offline."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from benchmarks.field.corpus import LOCK, RESERVE
from benchmarks.field.verify import read, runtime


def verify(data):
    runtime(data)
    assert data["manifests"] == [LOCK, RESERVE]
    assert (
        type(data["seed"]) is int and type(data["count"]) is int and data["count"] >= 2
    )
    assert len(data["rows"]) == 400
    accepted = Counter()
    guards = Counter()
    total = 0
    for n, (name, panel) in enumerate(
        [("nvrtc", "primary"), ("nvrtc-reserve", "reserve")]
    ):
        prior = read(name)
        assert prior["manifest"] == data["manifests"][n]
        assert prior["nvrtc"] == "12.6.77"
        assert len(prior["rows"]) == 200
        for i, ref in enumerate(prior["rows"]):
            row = data["rows"][200 * n + i]
            assert row["panel"] == panel and row["id"] == ref["id"] == i
            assert ref["compiled"] and row["ptx"] == ref["ptx"]
            assert row["failed"] == 0 and "failure" not in row
            if "rejected" in row:
                assert row["rejected"] and row["passed"] == 0
                assert "max_abs" not in row and not row["guards"]
                continue
            copies = {("primary", 150): 2, ("reserve", 58): 3}.get((panel, i), 1)
            assert row["passed"] == data["count"] * copies
            assert math.isfinite(row["max_abs"]) and row["max_abs"] >= 0
            if (panel, i) == ("primary", 71):
                assert row["max_abs"] == 0
                assert 0 <= row["unfused_different_launches"] <= data["count"]
                assert (
                    row["unfused_different_launches"]
                    <= row["unfused_different_bytes"]
                    <= row["output_bytes"]
                )
                assert row["unfused_max_delta"] == int(
                    row["unfused_different_bytes"] > 0
                )
            assert row["guards"]
            for reason, count in row["guards"].items():
                assert reason and type(count) is int and count > 0
                guards[reason] += count
            accepted[panel] += 1
            total += row["passed"]
    assert data["passed"] == sum(accepted.values()) > 0
    return accepted, total, guards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", nargs="?", type=Path, default=Path("evidence/ptx/full.json")
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Checks require Python assertions")
    counts, total, guards = verify(json.loads(args.report.read_bytes()))
    assert counts["primary"] == counts["reserve"] == 200
    print(
        dict(counts),
        total,
        "passing launches,",
        sum(guards.values()),
        "guard rejections",
    )


if __name__ == "__main__":
    main()
