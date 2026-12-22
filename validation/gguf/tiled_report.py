"""Check an A/B pair where only the Metal library may differ."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from .draft_report import IDENTITY, check


def compare(control, candidate):
    for row in (control, candidate):
        check(row, row)
    fields = (
        *IDENTITY,
        "profile",
        "draft_rows_requested",
        "draft_start",
        "graph_widths",
        "draft_head_calls",
    )
    if any(control[k] != candidate[k] for k in fields if k != "metal_sha256"):
        raise ValueError("Different workload, build or verifier behavior")
    if control["metal_sha256"] == candidate["metal_sha256"]:
        raise ValueError("Expected two Metal builds")
    a, b = control["sample"], candidate["sample"]
    if any(a[k] != b[k] for k in ("predicted_n", "draft_n", "draft_n_accepted")):
        raise ValueError("Changed generation length or draft acceptance")
    return dict(
        prompt_ratio=b["prompt_tps"] / a["prompt_tps"],
        decode_ratio=b["decode_tps"] / a["decode_tps"],
        wall_saved_s=a["wall_s"] - b["wall_s"],
        control=control,
        candidate=candidate,
    )


def counts(log):
    rows = Counter()
    for line in log:
        if "MP_TILE_COPY " not in line:
            continue
        match = re.search(r"MP_TILE_COPY (\d+) (\d+) (\d+) (\d+)", line)
        if not match:
            raise ValueError("Malformed transpose dispatch")
        x, y, z, w = map(int, match.groups())
        if min(x, y) < 64 or z <= 0 or w <= 0 or z * w > 65535:
            raise ValueError("Invalid transpose shape")
        rows[f"{x}x{y}x{z}x{w}"] += 1
    return rows


def read_pair(a, b, trace, *, q6=False):
    r = compare(json.loads(a.read_text()), json.loads(b.read_text()))
    if trace or q6:
        logs = [p.with_suffix(".server.log").read_text() for p in (a, b)]
        control, candidate = [counts(log.splitlines()) for log in logs]
        if not candidate or (control != candidate if q6 else bool(control)):
            raise ValueError("Unexpected transpose coverage")
        r["copy_dispatches"] = candidate
        if q6:
            from .verify_selected_report import server_count

            if "MP_Q6_TARGET" in logs[0]:
                raise ValueError("Vector projection active in control")
            r["vector_targets"] = server_count(r["candidate"], logs[1])
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pair", action="append", type=Path, nargs=2, required=True)
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument(
        "--trace", action="store_true", help="Tiled copies only in candidate"
    )
    trace.add_argument(
        "--q6",
        action="store_true",
        help="Same tiled copies in both runs, Q6 vectors only in candidate",
    )
    args = parser.parse_args()
    pairs = [read_pair(a, b, args.trace, q6=args.q6) for a, b in args.pair]
    with args.out.open("x") as f:
        json.dump(
            dict(
                protocol="Individual fresh greedy comparisons. Direct reference hashes must match. Only the Metal library changes within a pair. Wall time excludes loading.",
                pairs=pairs,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")
