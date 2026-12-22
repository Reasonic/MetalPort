"""Summarize matched single-request trials. Reject changed outputs and mixed builds."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from metalport.gguf import backend

IDENTITY = (
    "input_sha256",
    "model_sha256",
    "server_sha256",
    "metal_sha256",
    "llama_sha256",
    "common_sha256",
    "direct_metal_sha256",
    "direct_tokens_sha256",
    "direct_output_sha256",
    "context",
)


def check(row, control):
    if any(row[key] != control[key] for key in IDENTITY):
        raise ValueError("Different fixture or build")
    sample = row["sample"]
    if (
        row["first_mismatch_1based"]
        or not row["text_exact"]
        or sample["tokens_sha256"] != control["direct_tokens_sha256"]
        or sample["output_sha256"] != control["direct_output_sha256"]
        or sample["prompt_n"] + 2048 != control["context"]
        or sample["predicted_n"] != control["sample"]["predicted_n"]
        or sample["cache_n"] != 0
        or not row["graph_trace_requested"]
    ):
        raise ValueError("Changed answer, missing trace, or reused prompt")
    if not all(
        math.isfinite(sample[k]) and sample[k] > 0
        for k in (
            "wall_s",
            "first_s",
            "prompt_tps",
            "decode_tps",
            "prompt_ms",
            "predicted_ms",
        )
    ):
        raise ValueError("Invalid timing")
    if (
        not 0 < sample["first_s"] < sample["wall_s"]
        or not math.isclose(
            sample["prompt_tps"] * sample["prompt_ms"],
            1000 * sample["prompt_n"],
            rel_tol=1e-4,
        )
        or not math.isclose(
            sample["decode_tps"] * sample["predicted_ms"],
            1000 * (sample["predicted_n"] - 1),
            rel_tol=1e-4,
        )
    ):
        raise ValueError("Rate inconsistent with elapsed time")
    proposed = sample["draft_n"]
    limit = row["draft_rows_requested"]
    if (
        limit not in (0, 16384, 32768, 65536, 131072)
        or not 0 <= sample["draft_n_accepted"] <= proposed
        or not 0 <= row["draft_start"] < sample["prompt_n"]
        or bool(row["graph_widths"]) != bool(proposed)
        or bool(limit) != bool(row["draft_head_calls"])
        or (
            limit
            and (
                row["draft_head_calls"] < proposed
                or not row["draft_head_shapes"]
                or any(a != limit or b <= a for a, b in row["draft_head_shapes"])
            )
        )
    ):
        raise ValueError("Invalid draft coverage")
    if row["profile"] == backend.PROFILE:
        if proposed or limit or row["draft_start"]:
            raise ValueError("Expected direct control")
    elif not proposed or row["profile"] not in {
        f"{backend.PROFILE}+mtp{n}" for n in (1, 2, 3, 5)
    }:
        raise ValueError("Missing draft work")
    else:
        depth = int(row["profile"].split("+mtp")[-1])
        widths = [(int(w), n) for w, n in row["graph_widths"].items()]
        if (
            any(not 2 <= w <= depth + 1 or n <= 0 for w, n in widths)
            or sum((w - 1) * n for w, n in widths) != proposed
        ):
            raise ValueError("Verification widths disagree with proposals")
        if not row.get("draft_ms") or not 0 < row["draft_ms"] < sample["predicted_ms"]:
            raise ValueError("Missing or invalid proposal time")


def budget(row, rate=90):
    """Counterfactual estimates, holding acceptance and all other costs fixed."""
    sample = row["sample"]
    n = sample["predicted_n"] - 1
    proposal = row["draft_ms"]
    residual = sample["predicted_ms"] - proposal
    available = 1000 * n / rate - proposal
    return dict(
        verification_graphs=sum(row["graph_widths"].values()),
        residual_ms=residual,
        free_draft_tps=1000 * n / residual,
        residual_speedup_needed=residual / available if available > 0 else None,
    )


def summary(rows):
    direct = next((row for row in rows if row["profile"] == backend.PROFILE), None)
    if direct is None:
        raise ValueError("Missing direct control")
    groups = {}
    for row in rows:
        check(row, direct)
        key = f"{row['profile']}/rows={row['draft_rows_requested']}/start={row['draft_start']}"
        groups.setdefault(key, []).append(row)
    metrics = ("prompt_tps", "decode_tps", "first_s", "wall_s")
    return {
        k: dict(
            samples=len(g),
            median={m: median(r["sample"][m] for r in g) for m in metrics},
            wall_range_s=[
                min(r["sample"]["wall_s"] for r in g),
                max(r["sample"]["wall_s"] for r in g),
            ],
            **(
                {"estimates_at_90_tps": [budget(r) for r in g]}
                if g[0]["graph_widths"]
                else {}
            ),
        )
        for k, g in groups.items()
    }


def paired(rows):
    """Rows are in acquisition order after warmup, one fixture per group."""
    if len(rows) < 10 or len(rows) % 2:
        raise ValueError("Require at least five complete pairs")
    first_direct = rows[0]["profile"] == backend.PROFILE
    savings = []
    candidates = set()
    for i in range(0, len(rows), 2):
        control, candidate = rows[i : i + 2]
        if first_direct == bool((i // 2) % 2):
            control, candidate = candidate, control
        if (
            control["profile"] != backend.PROFILE
            or candidate["profile"] == backend.PROFILE
        ):
            raise ValueError("Expected alternating pairs")
        candidates.add(
            (
                candidate["profile"],
                candidate["draft_rows_requested"],
                candidate["draft_start"],
            )
        )
        savings.append(
            100 * (1 - candidate["sample"]["wall_s"] / control["sample"]["wall_s"])
        )
    if len(candidates) != 1:
        raise ValueError("Changed candidate settings")
    return dict(savings_pct=savings, median_savings_pct=median(savings))


def report(rows, *, pairs=False):
    if not rows:
        raise ValueError("Empty experiment")
    inputs = {}
    for row in rows:
        inputs.setdefault(row["input_sha256"], []).append(row)
    result = dict(
        protocol="Fresh greedy b13044 requests. Wall time includes the full prompt and generation, excluding model loading and hashing. Each fixture shares build and direct-answer hashes.",
        runs=rows,
        summary={key: summary(group) for key, group in inputs.items()},
    )
    if pairs:
        result["alternating_pairs"] = {
            key: paired(group) for key, group in inputs.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument(
        "--pairs",
        action="store_true",
        help="Require at least five alternating pairs in acquisition order per fixture",
    )
    args = parser.parse_args()
    if len({p.resolve() for p in args.inputs}) != len(args.inputs):
        parser.error("Duplicate input files")
    result = report([json.loads(p.read_text()) for p in args.inputs], pairs=args.pairs)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
