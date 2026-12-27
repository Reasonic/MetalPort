"""Validate counterbalanced trials and archive the original paired times."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median

BACKENDS = ("ggml", "rust", "rust_compact", "rust_kv")
ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(root):
    info = json.loads((root / "manifest.json").read_bytes())
    require(sha(root / "input") == info["embedding_sha256"], "Input changed")
    for name, w in info["weights"].items():
        file = "weight" if len(info["weights"]) == 1 else name
        require(sha(root / file) == w["sha256"], f"Changed {name}")
    info["reference_sha256"] = sha(root / "reference")
    return info


def summarize(base, candidate):
    gains = [100 * (a - b) / a for a, b in zip(base, candidate, strict=True)]
    mid = median(gains)
    mad = median(abs(v - mid) for v in gains)
    wins = sum(v > 0 for v in gains)
    return dict(paired_saving_pct=round(mid, 3), mad_pct_points=round(mad, 3), wins=wins,
                clears_screen=mid > max(3, 2 * mad) and wins > len(base) / 2)


def measure(root, model, n):
    stem = root / f"{model}-{n}"
    log = stem.with_suffix(".log").read_text().strip()
    ok = re.search(r"^PASS (\d+) positions, (\d+) matched rounds, all output bytes identical$", log, re.MULTILINE)
    require(ok and int(ok[1]) == n, f"Missing quality gate for {stem}")
    rounds = int(ok[2])
    require(rounds >= 8 and rounds % 8 == 0, "Partial cycles")
    dispatch = re.search(r"dispatches (\d+) raw (\d+) compact (\d+) offsets (\d+)", log)
    require(dispatch, "Missing plan metadata")
    out = dict(rounds=rounds, bitwise_equal=True, dispatches=int(dispatch[1]),
               raw_commands=int(dispatch[2]), compact_commands=int(dispatch[3]),
               offset_updates=int(dispatch[4]))
    if n == 4:
        cos = [float(v) for v in re.findall(r"fp64_cosine_[01] ([\d.]+)", log)]
        require(len(cos) == 2 and min(cos) > .9999, "Independent reference failed")
        out["fp64_cosine"] = cos
    names = BACKENDS[:2] if model == "projection" else BACKENDS
    times = {name: [] for name in names}
    with stem.with_suffix(".csv").open() as f:
        rows = csv.DictReader(f)
        for i in range(rounds):
            first = (i + i // 2) % 2
            order = ORDER[i % 4] if len(names) == 4 else (first, 1 - first)
            for index in order:
                row = next(rows, None)
                require(row and int(row["round"]) == i and row["backend"] == names[index]
                        and int(row["input"]) == (i + i // 4) % 2 and int(row["ns"]) > 0,
                        f"Invalid trial for {stem}, round {i}")
                times[names[index]].append(int(row["ns"]))
        require(next(rows, None) is None, "Unexpected trial")
    out["median_us"] = {k: median(v) / 1000 for k, v in times.items()}
    out["comparisons"] = {k: summarize(times["ggml"], times[k]) for k in names[1:]}
    out["times_ns"] = times
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path(".cache/rust_layer"))
    p.add_argument("--device", required=True)
    args = p.parse_args()
    root = args.root
    result = dict(device=args.device, metal_sha256=sha(args.library), binary_sha256=sha(root / "layer"),
                  unit="synchronized resident wall time", inputs={}, runs={})
    for model in ("smol", "q25", "projection"):
        result["inputs"][model] = manifest(root / model)
        for n in (4, 17, 128, 512, 2048):
            case = measure(root, model, n)
            result["runs"][f"{model}-{n}"] = case
            print(model, n, *(round(v, 2) for v in case["median_us"].values()),
                  [v["paired_saving_pct"] for v in case["comparisons"].values()])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
