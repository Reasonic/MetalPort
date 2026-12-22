"""Benchmark repeatable offline 671B generation with a lock and reference run."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

from .v3_ranges import Checkpoint, add_model, digest, verify
from .v3_verify import compare_repeat, describe, pair


def step_weights(ckpt, rank):
    """Count distinct ranges selected by each forward, independent of OS caching."""
    shared = {s for layer in range(-1, 62) for s in ckpt.spans((layer, None))}
    seen = set()
    result = []
    for step in range(len(rank["tokens"])):
        spans = shared.copy()
        routes = rank["routes"][58 * step : 58 * (step + 1)]
        for layer, positions, _ in routes:
            for expert in {e for row in positions for e in row}:
                spans.update(ckpt.spans((layer, expert)))
        result.append(
            dict(
                active_bytes=sum(b - a for _, a, b in spans),
                new_bytes=sum(b - a for _, a, b in spans - seen),
            )
        )
        seen.update(spans)
    return result


def timing(summary, wall):
    steps = summary["step_seconds"]
    verify(len(steps) >= 2, "Need prefill and at least one cached token")
    verify(math.isfinite(wall) and wall >= summary["seconds"], "Invalid wall time")
    # The first prediction comes from prefill. Only count later tokens for decode.
    return dict(
        process_wall_s=wall,
        worker_s=summary["seconds"],
        prefill_s=steps[0],
        decode_s_per_token=sum(steps[1:]) / (len(steps) - 1),
        decode_tokens_per_s=(len(steps) - 1) / sum(steps[1:]),
    )


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    add_model(parser)
    for name in ("cache", "reference", "lock", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repeat")
    reference = pair(args.reference)
    ckpt = Checkpoint(args.cache, model=args.model)
    summary, ranges = describe(ckpt, reference)
    verify(len(summary["tokens"]) >= 2, "Reference needs at least two predictions")
    verify(sorted(json.loads(args.lock.read_bytes())) == ranges, "Weight lock mismatch")
    tokenizer = Tokenizer.from_file(str(ckpt.root / "tokenizer.json"))
    result = dict(
        model=args.model,
        revision=ckpt.revision,
        torch=summary["torch"],
        prompt_ids=summary["prompt"],
        prompt=tokenizer.decode(summary["prompt"], skip_special_tokens=False),
        generated_ids=summary["tokens"],
        generated=tokenizer.decode(summary["tokens"], skip_special_tokens=False),
        sha256_lock=digest(args.lock),
        active_bytes=summary["sizes"],
        step_weights=step_weights(ckpt, reference[0]),
        ranges=len(ranges),
        trials=[],
    )
    verify(
        sum(step["new_bytes"] for step in result["step_weights"]) == summary["sizes"],
        "Step weights differ from total active weights",
    )
    args.out.mkdir(parents=True, exist_ok=False)
    for index in range(args.repeats):
        out = args.out / f"run-{index + 1}"
        command = [
            sys.executable,
            "-m",
            "benchmarks.field.v3_stream",
            str(args.cache),
            str(out),
            "--model",
            args.model,
            "--lock",
            str(args.lock),
            "--steps",
            str(len(summary["tokens"])),
            "--prompt",
            *map(str, summary["prompt"]),
        ]
        start = perf_counter()
        subprocess.run(
            command,
            check=True,
            env={
                **os.environ,
                "PYTORCH_ENABLE_MPS_FALLBACK": "0",
                "HF_HUB_OFFLINE": "1",
            },
        )
        elapsed = perf_counter() - start
        ranks = pair(out)
        verify(
            all(r["locked"] and not r["downloads_enabled"] for r in ranks)
            and digest(args.lock) == result["sha256_lock"],
            "Require offline weights and unchanged lock",
        )
        row = timing(compare_repeat(ckpt, reference, ranks), elapsed)
        print(f"Verified run {index + 1}", row, flush=True)
        result["trials"].append(row)
    result["medians"] = {
        k: median(t[k] for t in result["trials"]) for k in result["trials"][0]
    }
    result["all_exact"] = True
    payload = json.dumps(result, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
