"""Attribute complete sampled GPU graphs without treating diagnostic timings as throughput."""

from collections import Counter, defaultdict
from statistics import mean
from pathlib import Path
import argparse
import math
import json

KINDS = {1: "draft_prompt", 2: "draft_step", 3: "prompt", 4: "verification"}


def label(ops, shape):
    first = ops.split("+")[0].split("~")[0]
    if first == "MUL_MAT":
        return "projection " + shape.split("/")[1].split("x1x1")[0]
    if first == "CONT":
        return "copy " + shape.split("/")[0]
    return first


def summarize(lines):
    phases = {}
    rows = defaultdict(list)
    for line in lines:
        if line.startswith("MPPHASE "):
            _, g, k, w, out, n = map(str, line.split())
            if g in phases or int(k) not in KINDS:
                raise ValueError("Invalid or duplicate phase")
            phases[g] = (KINDS[int(k)], int(w), int(out), int(n))
        if line.startswith("MPTRACE "):
            _, g, a, b, n, group, ops, shape, time = line.split()
            ms = float(time)
            if not math.isfinite(ms) or ms < 0:
                raise ValueError("Invalid duration")
            rows[g].append((int(a), int(b), int(n), ops, shape, ms))
    if not rows or set(rows) != set(phases):
        raise ValueError("Missing phase or measurements")
    graphs = defaultdict(list)
    for key, (kind, width, outputs, size) in phases.items():
        cursor = 0
        times = Counter()
        counts = Counter()
        queries = set()
        for start, stop, n, ops, shape, ms in sorted(rows[key]):
            if start != cursor or size != n or not start < stop <= size:
                raise ValueError("Invalid interval coverage")
            cursor = stop
            if ops.startswith("FLASH_ATTN_EXT"):
                queries.add(int(shape.split("/")[0].split("x")[2]))
            op = label(ops, shape)
            times[op] += ms
            counts[op] += 1
        if cursor != size or len(queries) != 1:
            raise ValueError("Incomplete graph or ambiguous query length")
        q = queries.pop()
        if (
            (kind == "verification" and not 2 <= outputs == q <= 8)
            or (kind in ("draft_prompt", "prompt") and q < 256)
            or (kind == "draft_step" and q != 1)
        ):
            raise ValueError("Unexpected phase dimensions")
        graphs[f"{kind}/{q}"].append(
            dict(
                graph=int(key),
                nodes=size,
                max_projection_width=width,
                total_ms=sum(times.values()),
                ms=dict(times.most_common()),
                counts=dict(counts),
            )
        )
    return {
        name: dict(
            graphs=group,
            mean_total_ms=mean(g["total_ms"] for g in group),
            mean_ms={
                k: mean(g["ms"].get(k, 0) for g in group)
                for k in sorted(set().union(*(g["ms"] for g in group)))
            },
        )
        for name, group in graphs.items()
    }


def report(row, lines):
    s = row["sample"]
    if (
        not row["text_exact"]
        or row["first_mismatch_1based"]
        or s["cache_n"]
        or s["tokens_sha256"] != row["direct_tokens_sha256"]
        or s["output_sha256"] != row["direct_output_sha256"]
    ):
        raise ValueError("Changed output or cached prompt")
    phases = summarize(lines)
    if not {"prompt", "draft_prompt", "verification"} <= {
        key.split("/")[0] for key in phases
    }:
        raise ValueError("Missing target or draft phase")
    return dict(
        protocol="GPU command-buffer durations grouped by the first encoded operation, including fused neighbors. Diagnostic samples only. The width after the slash is from the attention query. No claim of steady-state throughput.",
        request=row,
        phases=phases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.run.with_suffix(".server.log").open() as log:
        result = report(json.loads(args.run.read_text()), log)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
