"""Audit a b13044 target-only verifier sweep against two fresh direct controls."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from metalport.gguf import backend, orders
from .verification_fixture import prompt_batches

WIDTHS = (1, 2, 3, 4, 6, 8)
# Two width-four trials bookend the other speculative widths to expose drift.
SCHEDULE = (1, 4, 2, 8, 3, 6, -2, -3, -4, -6, -8, 4)


def validate_control(folder):
    control = json.loads((folder / "control.json").read_text())
    n, count, *ids = map(int, (folder / "ids.txt").read_text().split())
    row = control["sample"]
    if "prompt_ends" in control:
        ends = prompt_batches((folder / "server.log").read_text(errors="replace"), n)
        recorded = list(map(int, (folder / "ids.txt.ends").read_text().split()))
        if recorded != ends or control["prompt_ends"] != ends:
            raise ValueError("Prompt boundaries differ from server log")
    if (
        n <= 0
        or not 2 <= count <= 2048
        or len(ids) != n + count
        or any(i < 0 for i in ids)
        or orders.digest(ids[:n]) != control["input_sha256"]
        or orders.digest(ids[n:]) != row["tokens_sha256"]
        or control["server_sha256"] != backend.SERVER
        or control["profile"] != backend.PROFILE
        or control["context"] != n + 2048
        or row["prompt_n"] != n
        or row["predicted_n"] != count
        or row["cache_n"]
        or row["draft_n"]
    ):
        raise ValueError("Invalid direct control")
    return control


def check_trial(row, signed, count, *, direct_mask=None):
    width = abs(signed)
    forced = width - 1 if signed < 0 else 0
    # A rejection at guess i commits the pending token and i-1 good guesses.
    tail = count - 1 - forced * (forced + 1) // 2
    expected = forced + math.ceil(tail / width)
    if (
        row.get("audit_token", 0)
        or row.get("clean_split", 0)
        or row.get("direct_mask") != direct_mask
        or row["width"] != width
        or row["forced"] != forced
        or row["post_first"] != count - 1
        or row["cycles"] != expected
        or (forced and tail < 1)
        or not 0 <= row["first_mismatch_1based"] <= count
        or row["peak_rss_bytes"] <= 0
    ):
        raise ValueError("Invalid cycle or rejection accounting")
    parts = [row[k + "_ms"] for k in ("dispatch", "sync", "select", "commit")]
    values = [*parts, row["prompt_ms"], row["decode_ms"]]
    if (
        not all(math.isfinite(v) and v > 0 for v in values)
        or sum(parts) > row["decode_ms"] * 1.0001
    ):
        raise ValueError("Invalid timing")
    return row["first_mismatch_1based"] == 0


def summarize(rows, count, repeat=None):
    if len(rows) != len(SCHEDULE):
        raise ValueError("Incomplete sweep")
    timings = {width: [] for width in WIDTHS}
    failed = []
    schedule = SCHEDULE
    if repeat is not None:
        schedule += (6, 8, 8, 6)
        rows = [*rows, *repeat]
    for signed, row in zip(schedule, rows, strict=True):
        if not check_trial(row, signed, count):
            failed.append(signed)
        if signed > 0:
            timings[signed].append(row)
    summary = {}
    for width, samples in timings.items():
        if width in failed or -width in failed:
            continue
        ms = median(r["decode_ms"] for r in samples)
        cycles = samples[0]["cycles"]
        summary[width] = {
            "samples": len(samples),
            "cycles": cycles,
            "post_first_per_cycle": (count - 1) / cycles,
            "cycle_ms": ms / cycles,
            "target_only_tps": (count - 1) * 1000 / ms,
            "headroom_ms_per_cycle_at_90": ((count - 1) * 1000 / 90 - ms) / cycles,
        }
    return summary, failed


def verify_boundaries(controls, trials):
    ends = controls[0].get("prompt_ends")
    if not ends or any(c.get("prompt_ends") != ends for c in controls):
        raise ValueError("Need matching logged prefill boundaries")
    if any(r.get("prompt_ends") != ends for r in trials):
        raise ValueError("Probe did not replay the server's prefill boundaries")


def audit(directory, lib):
    stock, packed = [validate_control(directory / k) for k in ("stock", "packed")]
    if (
        stock["variant"] != "stock"
        or stock["metal_sha256"] != backend.STOCK
        or packed["variant"] != "packed"
        or packed["metal_sha256"] != backend.sha(lib / "libggml-metal.1.dylib")
        or stock["model_sha256"] != packed["model_sha256"]
        or stock["input_sha256"] != packed["input_sha256"]
        or any(
            stock["sample"][k] != packed["sample"][k]
            for k in ("output_sha256", "tokens_sha256")
        )
    ):
        raise ValueError("Mismatched controls")
    rows = [
        json.loads(line)
        for line in (directory / "blocks.jsonl").read_text().splitlines()
    ]
    repeats = directory / "repeat.jsonl"
    retry = None
    if repeats.exists():
        retry = [json.loads(line) for line in repeats.read_text().splitlines()]
    verify_boundaries([stock, packed], rows + (retry or []))
    summary, failed = summarize(rows, packed["sample"]["predicted_n"], retry)
    report = {
        "protocol": "b13044 target only, no drafting. Each trial prefills again. Seven rollback slots. Negative widths force rejection at successive guess positions. Zero first_mismatch_1based means exact target IDs.",
        "stock": stock,
        "packed": packed,
        "libllama_sha256": backend.sha(lib / "libllama.1.dylib"),
        "schedule": SCHEDULE,
        "trials": rows,
        "failed_widths": failed,
        "synthetic_bounds": summary,
    }
    if retry is not None:
        report["additional_trials"] = retry
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("directory", "lib", "out"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    report = audit(args.directory, args.lib)
    with args.out.open("x") as dest:
        json.dump(report, dest, indent=2, allow_nan=False)
        dest.write("\n")
    print(report["synthetic_bounds"])
    if report["failed_widths"]:
        raise SystemExit("Some widths failed output parity")
