"""Check paired Q4 timings and match actual inputs across two Macs."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


def check(condition, message):
    if not condition:
        raise ValueError(message)


def workload(data):
    routed = "mlx" in data
    rows = {}
    for r in data["rows"]:
        key = (r["name"], r["n"])
        check(key not in rows, f"Duplicate workload {key}")
        if routed:
            check(r["exact"] is True, f"Changed output {key}")
        else:
            check(0 <= r["relative_l2"] < 1e-5, f"Failed oracle {key}")
        before, after = r["times_ms"]
        check(len(before) == len(after) >= 12, f"Incomplete timing {key}")
        check(all(isfinite(x) and x > 0 for x in before + after), f"Bad time {key}")
        a, b = median(before), median(after)
        wins = sum(t < c for c, t in zip(before, after, strict=True))
        check(
            isclose(a, r["control_ms"])
            and isclose(b, r["reuse_ms"])
            and isclose(a / b, r["speedup"])
            and wins == r["wins"],
            f"Summary disagrees with samples {key}",
        )
        rows[key] = r
    check(rows and data["hashes"], "Missing observations or tensors")
    return rows


def compare(first, second):
    fields = (
        "layer",
        "checkpoint",
        "hashes",
        "expert",
        "torch",
        "mlx",
        "baseline",
        "candidate",
    )
    for field in fields:
        check(first.get(field) == second.get(field), f"Different {field}")
    check(bool(first["checkpoint"]), "Missing checkpoint")
    a, b = workload(first), workload(second)
    check(a.keys() == b.keys(), "Different workloads")
    keys = ("x", "routes", "reordered") if "mlx" in first else ("inputs", "width")
    if first.get("candidate") == "paired":
        keys += ("paired",)
    results = []
    for key, r in a.items():
        other = b[key]
        for field in (*keys, "repeat"):
            check(r[field] == other[field], f"Different {field} at {key}")
        # Cross-chip arithmetic can differ even between two original controls.
        results.append(
            dict(
                name=key[0],
                n=key[1],
                identical_across_chips=r["output"] == other["output"],
                first_speedup=r["speedup"],
                second_speedup=other["speedup"],
                first_over_second_ms=r["reuse_ms"] / other["reuse_ms"],
            )
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            compare(
                *(json.loads(path.read_text()) for path in (args.first, args.second))
            ),
            indent=2,
        )
    )
