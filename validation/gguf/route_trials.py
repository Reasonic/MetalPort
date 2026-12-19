"""Compare Metal libraries with identical llama.cpp request settings."""

import argparse
import json
from pathlib import Path

from .order_trials import trial
from .orders import summarize


def compare(records):
    if not records.keys() >= {"release", "release2", "stock", "stock2"}:
        raise ValueError("Missing initial or final control")
    ref = records["release"]
    for name in ("release", "stock"):
        if records[name]["metal_sha256"] != records[name + "2"]["metal_sha256"]:
            raise ValueError("Control library changed")
    identities = set()
    summary = {}
    for name, record in records.items():
        if (
            not record["metal_sha256"]
            or any(
                record[k] != ref[k]
                for k in (
                    "profile",
                    "model",
                    "server_sha256",
                    "lengths",
                    "context",
                    "cpu_ple",
                    "tokens",
                    "repeats",
                )
            )
            or len(record["panels"]) != 1
            or record["repeats"] < 3
        ):
            raise ValueError("Inconsistent experiments")
        rows = trial(record)["rows"]
        keys = {(r["input_hash"], r["output_hash"]) for r in rows}
        if name in ("release", "release2", "stock", "stock2"):
            identities.update(keys)
        if any(r["input_hash"] != ref["panels"][0]["input_sha256"] for r in rows):
            raise ValueError("Prompt changed")
        summary[name] = summarize(record["panels"][0]["samples"])
    if len(identities) != 1:
        raise ValueError("Unstable controls")
    control = min(
        summary[k]["wall_s"] for k in ("release", "release2", "stock", "stock2")
    )
    for name, stats in summary.items():
        rows = trial(records[name])["rows"]
        stats["exact"] = sum(
            (r["input_hash"], r["output_hash"]) in identities for r in rows
        )
        stats["eligible"] = (
            stats["exact"] == len(rows) and stats["wall_s"] <= 0.97 * control
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = {p.stem: json.loads(p.read_bytes()) for p in args.directory.glob("*.json")}
    results = compare(data)
    for name, info in results.items():
        print(
            name,
            round(info["prompt_tps"], 2),
            round(info["wall_s"], 3),
            info["exact"],
            info["eligible"],
        )
    with args.output.open("x") as f:
        json.dump(dict(summary=results, records=data), f, indent=2, allow_nan=False)
        f.write("\n")
