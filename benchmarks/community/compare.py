"""Compare a local MetalPort report with the measured M5 results, offline."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

EVIDENCE = Path(__file__).resolve().parents[2] / "evidence"


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def match(local, baseline, keys):
    for key in keys:
        require(local[key] == baseline[key], f"Different {key} in the two reports")


def time_value(value):
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, "Invalid timing")
    return value


def row(name, unit, local, baseline):
    diff = 100 * (time_value(local) / time_value(baseline) - 1)
    label = (
        "same time"
        if abs(diff) < 0.05
        else f"{abs(diff):.1f}% {'less' if diff < 0 else 'more'} time"
    )
    return f"| {name} ({unit}) | {local:.3f} | {baseline:.3f} | {label} |"


def quick(local):
    for path in ("round129/m5.json", "round128/m5.json", "round127/m5.json", "round126/m5.json", "round125/m5.json", "round124/m5.json", "community/m5.json"):
        base = read(EVIDENCE / path)
        if local["software"]["runtime_sha256"] == base["software"]["runtime_sha256"]:
            break
    else:
        raise ValueError("No M5 reference for this MetalPort runtime hash")
    require(local["hardware"]["device"] == "mps", "Use an MPS report")
    require(local.get("tiled_attention")==base.get("tiled_attention"),
            "Tiled attention settings differ. Unset METALPORT_TILED_ATTENTION to compare with the default.")
    match(local, base, ("suite", "precision", "seed", "warmups", "repeats"))
    match(local["software"], base["software"], ("torch", "runtime_sha256"))
    require(len(local["cases"]) == len(base["cases"]), "Incomplete suite")
    measured, reference = list(local["cases"]), list(base["cases"])
    if "decode" in local:
        require(
            "decode" in base and len(local["decode"]) == len(base["decode"]),
            "Incomplete or unsupported decode suite",
        )
        measured.extend(local["decode"])
        reference.extend(base["decode"])
    rows = []
    for case, ref in zip(measured, reference, strict=True):
        match(case, ref, ("name", "shapes"))
        for route in ("native", "metalport"):
            t = case["timings"][route]
            samples = t["samples_ms"]
            require(
                len(samples) == base["repeats"] and 0 <= t["relative_l2"] <= 0.001,
                "Incomplete or inaccurate result",
            )
            actual = median(time_value(v) for v in samples)
            require(actual == t["median_ms"], "Median does not match samples")
            rows.append(
                row(f"{case['name']} · {route}", "ms", actual, ref["timings"][route]["median_ms"])
            )
    if "fastwan" in local:
        video, ref = local["fastwan"], base["fastwan"]
        try:
            match(
                video,
                ref,
                (
                    "recipe",
                    "model",
                    "settings",
                    "mlx",
                    "runner_sha256",
                    "prompt_sha256",
                    "join_queries",
                    "fused_rotary",
                ),
            )
        except ValueError as exc:
            rows.append(f"\nFastWan skipped. {exc}.")
        else:
            rows.append(row("FastWan denoising", "s", video["denoise_s"], ref["denoise_s"]))
            rows.append(row("FastWan total", "s", video["total_s"], ref["total_s"]))
    return rows


def qwen(data):
    ref = read(EVIDENCE / "round117/results.json")["results"]["qwen-source"]
    match(data, ref, ("mode", "device", "dtype", "fallback", "sha256"))
    require(data["calls"]["attention/dense_gqa_metal"] == 1536, "Unexpected attention path")
    tokens = ref["stats"][0]["tokens"]
    require(data["stats"][0]["tokens"] == tokens, "Reference tokens differ")
    rows = []
    for path, label in (("masked", "Native masked MPS"), ("dense", "MetalPort source")):
        samples = [v for v in data["stats"] if v["path"] == path]
        require([v["step"] for v in samples] == list(range(8)), "Missing Qwen trials")
        for v in samples:
            require(
                v["finite"]
                and v["repeat"]
                and v["tokens"] == tokens
                and 0 <= v["errors"][0] < 0.02
                and 0 <= v["errors"][1] < 0.005,
                f"Qwen {path} failed numerical checks",
            )
        official = median(v["ms"] for v in ref["stats"] if v["path"] == path and v["step"])
        rows.append(
            row("Qwen · " + label, "ms", median(time_value(v["ms"]) for v in samples[1:]), official)
        )
    return rows


def hunyuan(folder):
    ref = read(EVIDENCE / "round89/results.json")
    match(read(folder / "encode.json"), ref["encode"], ("prompts", "lengths", "shapes"))
    rows = []
    hashes = []
    for mode, label in (("native", "Native MPS"), ("dynamic", "MetalPort dynamic")):
        run = read(folder / f"224x384x17x20-89-{mode}.json")
        match(
            run,
            ref[mode],
            (
                "mode",
                "case",
                "seed",
                "checkpoint",
                "timesteps",
                "guidance",
                "shift",
                "device",
                "fallback",
            ),
        )
        require(len(run["rows"]) == 40, "Expected 40 predictions")
        hashes.append([item["sha256"] for item in run["rows"]] + [run["sha256"]])
        rows.append(row("HunyuanVideo · " + label, "s", run["denoise_s"], ref[mode]["denoise_s"]))
    require(hashes[0] == hashes[1], "Local HunyuanVideo predictions or final latents differ")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("report", nargs="?", type=Path, help="JSON from metalport benchmark")
    group.add_argument("--qwen", type=Path, help="Qwen source-mode report")
    group.add_argument("--hunyuan", type=Path, help="Directory with both denoising reports")
    args = parser.parse_args()
    try:
        if args.qwen:
            rows = qwen(read(args.qwen))
        elif args.hunyuan:
            rows = hunyuan(args.hunyuan)
        else:
            rows = quick(read(args.report))
    except (OSError, KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        parser.error(f"Cannot compare these results. {exc}")
    print("| Workload | Yours | M5 · 10 GPU cores · 32 GB | Difference |")
    print("| --- | ---: | ---: | ---: |")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
