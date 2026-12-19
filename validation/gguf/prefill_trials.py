"""Check fresh first-token measurements across otherwise identical Metal builds."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from .order_trials import trial
from .orders import summarize
from .trace_report import verify


def compare(records):
    if set(records) == {"staged", "joint"}:
        ref, candidate = records["staged"], "joint"
    elif set(records) == {"staged", "locality"}:
        ref, candidate = records["staged"], "locality"
    elif set(records) == {"packed", "staged"}:
        ref, candidate = records["packed"], "staged"
    elif set(records) == {"tiles", "packed"}:
        ref, candidate = records["tiles"], "packed"
    elif set(records) == {"pair", "tiles"}:
        ref, candidate = records["pair"], "tiles"
    elif set(records) == {"matrix", "pair"}:
        ref, candidate = records["matrix"], "pair"
    elif set(records) == {"fusion", "matrix"}:
        ref, candidate = records["fusion"], "matrix"
    elif set(records) == {"projection", "fusion"}:
        ref, candidate = records["projection"], "fusion"
    elif set(records) == {"moe", "projection"}:
        ref, candidate = records["moe"], "projection"
    elif set(records) == {"optimized", "moe"}:
        ref, candidate = records["optimized"], "moe"
    elif set(records) == {"grouped", "optimized"}:
        ref, candidate = records["grouped"], "optimized"
    elif set(records) in ({"release", "grouped"}, {"release", "stock", "grouped"}):
        ref, candidate = records["release"], "grouped"
    else:
        raise ValueError(
            "Compare consecutive builds (release, grouped, optimized, moe, projection, fusion, matrix, pair, tiles, packed, staged, locality or joint). "
            "Only the release comparison accepts a stock control."
        )
    controls = set(records) - {candidate}
    hashes = {r["metal_sha256"] for r in records.values()}
    if not all(hashes) or records[candidate]["metal_sha256"] in {
        records[name]["metal_sha256"] for name in controls
    }:
        raise ValueError("Missing or unchanged Metal backend")
    if ref["repeats"] < 3 or "--spec-type" in ref["options"]:
        raise ValueError("Need at least three runs without speculation")
    results = {str(n): {} for n in ref["lengths"]}
    for name, record in records.items():
        if record.get("source_sha256") != ref.get("source_sha256") or any(
            record[key] != ref[key]
            for key in (
                "server_sha256",
                "model",
                "profile",
                "options",
                "cpu_ple",
                "context",
                "lengths",
                "tokens",
                "repeats",
            )
        ):
            raise ValueError("Only the Metal library may change")
        trial(record)
        for control, panel in zip(ref["panels"], record["panels"]):
            if panel["input_sha256"] != control["input_sha256"]:
                raise ValueError("Prompt changed")
            for r in [panel["warmup"], *panel["samples"]]:
                if (
                    r["cache_n"]
                    or r["draft_n"]
                    or r["draft_n_accepted"]
                    or r["prompt_n"] != panel["length"]
                    or r["predicted_n"] != ref["tokens"]
                    or not 0 < r["first_s"] < r["wall_s"]
                    or any(
                        not math.isfinite(r[k]) or r[k] <= 0
                        for k in (
                            "prompt_tps",
                            "decode_tps",
                            "prompt_ms",
                            "predicted_ms",
                            "wall_s",
                        )
                    )
                ):
                    raise ValueError("Invalid timing or workload")
                for k in ("tokens_sha256", "output_sha256"):
                    if not r[k] or r[k] != control["warmup"][k]:
                        raise ValueError("Greedy output changed")
            results[str(panel["length"])][name] = summarize(panel["samples"])
    for stats in results.values():
        base = min(stats[k]["first_s"] for k in controls)
        stats["first_s_reduction_vs_best_control"] = (
            1 - stats[candidate]["first_s"] / base
        )
    return results


def pair_dispatches(log):
    """Count fused dispatches across the whole diagnostic log, including warmup."""
    counts = Counter(re.findall(r"^MPPAIR (\d+) (\d+)$", log, re.MULTILINE))
    return [
        {"tokens": int(tokens), "width": int(width), "dispatches": count}
        for (tokens, width), count in sorted(counts.items())
    ]


def packed_dispatches(log):
    counts = Counter(re.findall(r"^MPATTN (\d+) (\d+) (\d+)$", log, re.MULTILINE))
    return [
        {"queries": int(q), "keys": int(k), "capacity": int(c), "dispatches": n}
        for (q, k, c), n in sorted(counts.items(), key=lambda x: tuple(map(int, x[0])))
    ]


def profile_times(log):
    """Sum command-buffer durations by sampled graph. This run includes profiling overhead."""
    totals = {}
    for n, group, duration in re.findall(r"MPGPU (\d+) (\w+) (\d+\.\d+)", log):
        row = totals.setdefault(n, {})
        row[group] = round(row.get(group, 0) + float(duration), 6)
    if set(totals) != {"4", "8", "12", "16"} or any(
        row.get("FLASH_ATTN_EXT", 0) <= 0 for row in totals.values()
    ):
        raise ValueError("Incomplete diagnostic profile")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=Path)
    other = parser.add_mutually_exclusive_group(required=True)
    other.add_argument("--release", type=Path)
    other.add_argument("--optimized", type=Path)
    other.add_argument("--projection", type=Path)
    other.add_argument("--matrix", type=Path)
    other.add_argument("--tiles", type=Path)
    other.add_argument("--staged", type=Path)
    variant = parser.add_mutually_exclusive_group(required=True)
    variant.add_argument("--grouped", type=Path)
    variant.add_argument("--moe", type=Path)
    variant.add_argument("--fusion", type=Path)
    variant.add_argument("--pair", type=Path)
    variant.add_argument("--packed", type=Path)
    variant.add_argument("--locality", type=Path)
    variant.add_argument("--joint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile-log", type=Path)
    args = parser.parse_args()
    followup = args.locality or args.joint
    if followup and not args.staged:
        parser.error("--locality and --joint require --staged")
    if args.staged and not (args.packed or followup):
        parser.error("--staged requires --packed, --locality or --joint")
    if args.packed and not (args.tiles or args.staged):
        parser.error("--packed requires --tiles or --staged")
    if args.tiles and not (args.pair or args.packed):
        parser.error("--tiles requires --pair or --packed")
    if args.pair and not (args.matrix or args.tiles):
        parser.error("--pair requires --matrix or --tiles")
    if args.matrix and not (args.fusion or args.pair):
        parser.error("--matrix requires --fusion or --pair")
    if args.fusion and not (args.projection or args.matrix):
        parser.error("--fusion requires --projection or --matrix")
    if args.projection and not (args.moe or args.fusion):
        parser.error("--projection requires --moe or --fusion")
    if (args.moe and args.release) or (args.stock and not args.release):
        parser.error("--release requires --grouped and --stock requires --release")
    records = {
        k: json.loads(getattr(args, k).read_bytes())
        for k in (
            "release",
            "stock",
            "grouped",
            "optimized",
            "moe",
            "projection",
            "fusion",
            "matrix",
            "pair",
            "tiles",
            "packed",
            "staged",
            "locality",
            "joint",
        )
        if getattr(args, k)
    }
    report = {"medians": compare(records), "runs": records}
    if args.profile_log:
        log = args.profile_log.read_text()
        report["diagnostic_gpu_ms"] = profile_times(log)
        if args.packed or followup:
            report["diagnostic_packed_dispatches_including_warmup"] = packed_dispatches(
                log
            )
        if args.staged:
            diagnostic = json.loads(args.profile_log.with_suffix(".json").read_bytes())
            verify(diagnostic, records["staged" if followup else "packed"])
            if not diagnostic["metal_sha256"] or diagnostic["metal_sha256"] in {
                run["metal_sha256"] for run in records.values()
            }:
                raise ValueError("Need a separate diagnostic library")
            report["diagnostic"] = diagnostic
            for label in ("MPSTAGE", "MPPRODUCT"):
                counts = Counter(re.findall(rf"^{label} ([0-9 ]+)$", log, re.MULTILINE))
                if not counts:
                    raise ValueError(f"No {label} dispatches")
                report[label + "_including_warmup"] = dict(counts)
        if args.pair or args.packed or followup:
            report["diagnostic_pair_dispatches_including_warmup"] = pair_dispatches(log)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["medians"], indent=2))
