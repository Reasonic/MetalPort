"""Recompute the model comparison from saved trials without a GPU."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(path):
    report = json.loads(path.read_text())
    for key in ("logits_sha256", "cache_sha256"):
        if report[key]["compact"] != report[key]["v029"]:
            raise ValueError(f"{path} failed {key} parity")
    samples = report["samples_ms"]
    times = {}
    for label, data in samples.items():
        if len(data) != 6 or not all(math.isfinite(t) and t > 0 for t in data):
            raise ValueError(f"{path} has invalid samples for {label}")
        times[label] = median(data)
        if times[label] != report["median_ms"][label]:
            raise ValueError(f"{path} has inconsistent median for {label}")
    before = times["v029_warm"]
    after = times["compact_warm"]
    cache = report["extra_bytes"]
    wins = sum(
        old > new for old, new in zip(samples["v029_warm"], samples["compact_warm"])
    )
    return (
        f"| {path.stem} | {report['context']:,} | {times['native_warm']:.2f} "
        f"| {times['v029_fresh']:.2f} | {times['compact_fresh']:.2f} "
        f"| {before:.2f} | {after:.2f} | {times['native_warm'] / after:.2f}× "
        f"| {after / before - 1:+.2%} | {wins}/6 "
        f"| {cache['v029'] / 2**20:,.0f} → {cache['compact'] / 2**20:,.0f} |"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    rows = [summarize(path) for path in args.reports]
    print(
        "Eight tokens per run, median milliseconds. Warm change and wins use v0.29 as the baseline."
    )
    print()
    print(
        "| File | Context | Native | Old fresh | New fresh | Old warm | New warm | Warm vs native | Warm time change | Wins | Extra MiB |"
    )
    print(
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    print(*rows, sep="\n")
