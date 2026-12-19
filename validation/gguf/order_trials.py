"""Compare complete runs from orders.py with the same fresh input tokens."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from .benchmark import profile_flags
from .compare import summarize


def trial(record):
    """Convert streamed panels to the common GGUF latency and exactness checks."""
    name = record["profile"]
    options = profile_flags(name)
    lengths = record["lengths"]
    if (
        record["options"] != options
        or record["greedy"] is not True
        or record.get("followups")
        or not lengths
        or len(set(lengths)) != len(lengths)
        or [p["length"] for p in record["panels"]] != lengths
    ):
        raise ValueError("Unexpected settings or incomplete panels")
    rows = []
    for panel in record["panels"]:
        if len(panel["samples"]) != record["repeats"]:
            raise ValueError("Incomplete trial")
        for r in panel["samples"]:
            if (
                r["cache_n"] != 0
                or r["prompt_n"] != panel["length"]
                or r["predicted_n"] != record["tokens"]
                or not 0 < r["first_s"] < r["wall_s"]
                or (r["draft_n"] and "--spec-type" not in options)
            ):
                raise ValueError("Unmatched fresh workload")
            rows.append(
                dict(
                    case=str(panel["length"]),
                    input_hash=panel["input_sha256"],
                    output_hash=(r["tokens_sha256"], r["output_sha256"]),
                    wall_ms=r["wall_s"] * 1000,
                    predicted_per_second=r["decode_tps"],
                    **{
                        k: r[k]
                        for k in (
                            "prompt_n",
                            "predicted_n",
                            "prompt_ms",
                            "predicted_ms",
                            "draft_n",
                            "draft_n_accepted",
                        )
                    },
                )
            )
    return dict(
        profile=name,
        rows=rows,
        model=record["model"],
        server_hash=record["server_sha256"],
        metal_sha256=record.get("metal_sha256"),
        context=record["context"],
        cpu_ple=record["cpu_ple"],
    )


def compare(records):
    profiles = {r["profile"]: trial(r) for r in records}
    if len(profiles) != len(records) or not {"plain", "recheck"} <= profiles.keys():
        raise ValueError("Need unique trials with both plain and recheck controls")
    return summarize(profiles)


def followup_stats(record):
    """Report paired medians only when the same inputs have stable fresh controls."""
    if (
        not record["followups"]
        or [p["length"] for p in record["panels"]] != record["lengths"]
    ):
        raise ValueError("Expected complete follow-up panels")
    results = {}
    for panel in record["panels"]:
        pairs = panel["pairs"]
        seen = set()
        outputs = {}
        hits = matches = 0
        previous = None
        for pair in pairs:
            key = pair["input_sha256"]
            index = (key, pair["trial"])
            cold, hot = pair["fresh"], pair["reused"]
            identity = (cold["tokens_sha256"], cold["output_sha256"], cold["prompt_n"])
            exact = (hot["tokens_sha256"], hot["output_sha256"]) == identity[:2]
            if (
                key == previous
                or index in seen
                or pair["trial"] not in range(record["repeats"])
                or outputs.setdefault(key, identity) != identity
                or cold["cache_n"]
                or not 0 <= hot["cache_n"] < cold["prompt_n"]
                or hot["cache_n"] + hot["prompt_n"] != cold["prompt_n"]
                or pair["exact"] != exact
                or any(
                    r["predicted_n"] != record["tokens"]
                    or r["draft_n"]
                    or not isfinite(r["wall_s"])
                    or not 0 < r["first_s"] < r["wall_s"]
                    for r in (cold, hot)
                )
            ):
                raise ValueError("Invalid pair or unstable control")
            previous = key
            seen.add(index)
            matches += exact
            hits += hot["cache_n"] > 0
        if len(outputs) != 3 or len(seen) != 3 * record["repeats"]:
            raise ValueError("Missing question or trial")
        times = {
            side: median(p[side]["wall_s"] for p in pairs)
            for side in ("fresh", "reused")
        }
        results[panel["length"]] = dict(
            pairs=len(pairs),
            matches=matches,
            hits=hits,
            fresh_s=times["fresh"],
            reused_s=times["reused"],
            speedup=times["fresh"] / times["reused"]
            if hits == matches == len(pairs)
            else None,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    records = [json.loads(p.read_bytes()) for p in args.runs]
    if len(records) == 1 and records[0].get("followups"):
        if args.save:
            parser.error("Use --save only with fresh comparisons")
        print(json.dumps(followup_stats(records[0]), indent=2))
        return
    summary = compare(records)
    for name, s in summary["profiles"].items():
        print(name, f"{s['wall_speedup']:.3f}x", "exact" if s["exact"] else "changed")
    print("Recommended", summary["recommended"], summary["options"])
    if args.save:
        with args.save.open("x") as f:
            json.dump(
                dict(summary=summary, records=records), f, indent=2, allow_nan=False
            )
            f.write("\n")


if __name__ == "__main__":
    main()
