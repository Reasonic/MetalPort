"""Validate complete sampled Metal graphs and report command-buffer costs."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from .order_trials import trial


def aggregate(lines):
    graphs = defaultdict(list)
    audit = defaultdict(list)
    for line in lines:
        if line.startswith("MPAUDIT "):
            _, graph, start, stop, size, ops = line.split()
            audit[int(graph)].append((int(start), int(stop), int(size), ops))
            continue
        if not line.startswith("MPTRACE "):
            continue
        _, graph, start, stop, size, group, ops, shape, duration = line.split()
        ms = float(duration)
        if not math.isfinite(ms) or ms < 0:
            raise ValueError("Invalid GPU duration")
        graphs[int(graph)].append(
            (int(start), int(stop), int(size), group, ops, shape, ms)
        )
    if set(graphs) != {4, 8, 12, 16}:
        raise ValueError("Missing or unexpected sample")
    if set(audit) != {g - 1 for g in graphs}:
        raise ValueError("Missing or unexpected unmodified graph")
    normal = {}
    for graph, parts in sorted(audit.items()):
        cursor = 0
        n = parts[0][2]
        counts = Counter()
        joins = Counter()
        for start, stop, size, operations in sorted(parts):
            if size != n or start != cursor or not start < stop <= n:
                raise ValueError(f"Broken audit interval in graph {graph}")
            cursor = stop
            ops = operations.split("+")
            counts.update(ops)
            for i, op in enumerate(ops):
                if op == "SIGMOID" and i + 1 < len(ops):
                    if ops[i + 1] == "MUL":
                        joins["SIGMOID+MUL"] += 1
                    elif ops[i + 1 : i + 3] == ["SIGMOID", "MUL"]:
                        joins["SIGMOID+SIGMOID+MUL"] += 1
        if cursor != n or not counts["FLASH_ATTN_EXT"]:
            raise ValueError(f"Incomplete unmodified graph {graph}")
        normal[str(graph)] = dict(
            nodes=n, buffers=len(parts), encodes=counts, adjacent=joins
        )
    report = {}
    groups = defaultdict(float)
    buckets = defaultdict(list)
    for graph in sorted(graphs):
        rows = graphs[graph]
        n = rows[0][2]
        cursor = 0
        totals = defaultdict(float)
        for start, stop, size, group, ops, shape, ms in sorted(rows):
            if size != n or start != cursor or not start < stop <= n:
                raise ValueError(f"Broken interval in graph {graph} at {cursor}")
            cursor = stop
            totals[group] += ms
            groups[group] += ms
            buckets[group, ops, shape].append(ms)
        if cursor != n or totals["other"] <= 0 or totals["FLASH_ATTN_EXT"] <= 0:
            raise ValueError(f"Incomplete graph {graph}")
        report[str(graph)] = dict(
            nodes=n, buffers=len(rows), ms={k: round(v, 6) for k, v in totals.items()}
        )
    total = sum(groups.values())
    costs = [
        dict(
            group=g,
            operations=o,
            shape=s,
            buffers=len(times),
            ms=round(sum(times), 6),
            group_pct=round(100 * sum(times) / groups[g], 4) if groups[g] else None,
            total_pct=round(100 * sum(times) / total, 4),
        )
        for (g, o, s), times in buckets.items()
    ]
    return dict(
        graphs=report,
        normal_schedule=normal,
        total_ms=round(total, 6),
        costs=sorted(costs, key=lambda row: -row["ms"]),
    )


def verify(run, ref):
    trial(run)
    if not run.get("metal_sha256") or run["metal_sha256"] == ref["metal_sha256"]:
        raise ValueError("Need a separate Metal library")
    for key in (
        "server_sha256",
        "profile",
        "options",
        "model",
        "source_sha256",
        "cpu_ple",
        "context",
        "lengths",
        "tokens",
    ):
        if run.get(key) != ref.get(key):
            raise ValueError(f"Changed {key}")
    if not run["repeats"] or "--spec-type" in run["options"]:
        raise ValueError("Need a fresh non-speculative repeat")
    for panel, expected in zip(run["panels"], ref["panels"], strict=True):
        if panel["input_sha256"] != expected["input_sha256"]:
            raise ValueError("Changed prompt")
        for row in [panel["warmup"], *panel["samples"]]:
            if (
                row["cache_n"]
                or row["draft_n"]
                or row["draft_n_accepted"]
                or row["prompt_n"] != panel["length"]
                or row["predicted_n"] != run["tokens"]
                or any(
                    row[k] != expected["warmup"][k]
                    for k in ("tokens_sha256", "output_sha256")
                )
            ):
                raise ValueError("Changed workload or output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path, help="Archived packed comparison")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record = json.loads(args.run.read_bytes())
    verify(record, json.loads(args.reference.read_bytes())["runs"]["packed"])
    with args.run.with_suffix(".log").open() as log:
        result = aggregate(log)
    result["diagnostic"] = record
    with args.output.open("x") as out:
        print(json.dumps(result, indent=2), file=out)
