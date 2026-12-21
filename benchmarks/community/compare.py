"""Compare a local MetalPort report with the measured M5 results, offline."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from . import causal_check, decode_check
else:
    import causal_check
    import decode_check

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
    # One runtime can use different MPS kernels on different PyTorch builds.
    software = local["software"]
    runtime_found = False
    for path in (
        "community/selection/m5.json", "community/selection/m5-2.14.0.json",
        "community/selection/m5-2.15.0.json",
        "community/hardware/m5.json", "community/hardware/m5-2.14.0.json",
        "field/gaps/m5.json", "field/gaps/m5-2.14.0.json",
        "field/continuity/m5.json",
        "field/continuity/m5-2.14.0.json",
        "ptx/full-community.json", "ptx/community.json", "field/recheck.json", "field/m5.json", "restore/m5.json", "nextB/m5.json", "frontier/m5.json", "round204/m5.json", "round174/m5.json", "round144/m5.json", "round139/m5.json", "round138/m5.json", "round137/m5.json", "round136/m5.json", "round135/m5.json", "round134/m5.json", "round133/m5.json", "round132/m5.json", "round131/m5.json", "round130/m5.json", "round129/m5.json", "round128/m5.json",
        "round127/m5.json", "round126/m5.json", "round125/m5.json",
        "round124/m5.json", "community/m5.json",
    ):
        base = read(EVIDENCE / path)
        if software["runtime_sha256"] == base["software"]["runtime_sha256"]:
            runtime_found = True
            if software["torch"] == base["software"]["torch"]:
                break
    else:
        if runtime_found:
            raise ValueError("No M5 reference for this PyTorch version on this MetalPort runtime")
        raise ValueError("No M5 reference for this MetalPort runtime hash")
    require(local["hardware"]["device"] == "mps", "Use an MPS report")
    require(local.get("autotune") == base.get("autotune"),
            "Automatic tuning settings differ. Unset METALPORT_AUTOTUNE to compare.")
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
    if "fastwan" in local and "fastwan" not in base:
        rows.append("\nFastWan skipped. No video reference for this build.")
    elif "fastwan" in local:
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


def qwen_local_only(check):
    return check is not None and (check["explicit"] or check["torch"] != "2.9.1")


def qwen(data):
    ref = read(EVIDENCE / "round117/results.json")["results"]["qwen-source"]
    match(data, ref, ("mode", "device", "dtype", "fallback", "sha256"))
    check = data.get("prefill_check")
    if "prefill_check" in data:
        causal_check.validate(check, data["dtype"])
    fp32 = data.get("fp32_decode",False)
    require(
        type(fp32) is bool and ("fp32_decode" not in data or "decode_check" in data),
        "Missing decode audit or invalid precision",
    )
    if "decode_check" in data:
        audit = data["decode_check"]
        require(isinstance(audit, dict) and check is not None, "Missing prefill or decode check")
        decode_check.validate(audit.get("masked"), 192)
    tokens = ref["stats"][0]["tokens"]
    require(
        data["stats"][0]["tokens"] == tokens,
        "Reference tokens differ. All paths share the native MPS prompt cache. "
        "Run benchmarks/community/causal_check.py on the benchmark Mac with "
        f"PYTORCH_ENABLE_MPS_FALLBACK=0 before comparing timings. See {causal_check.ISSUE}",
    )
    require(data["calls"]["attention/dense_gqa_metal"] == 1536, "Unexpected attention path")
    rows = []
    for path, label in (("masked", "Native masked MPS"), ("dense", "MetalPort source")):
        if fp32 and path == "masked":
            label += " (FP32 attention)"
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
        elapsed = median(time_value(v["ms"]) for v in samples[1:])
        if fp32 or qwen_local_only(check):
            rows.append(f"| Qwen · {label} (ms) | {elapsed:.3f} | — | Local only |")
        else:
            rows.append(row("Qwen · " + label, "ms", elapsed, official))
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
            data = read(args.qwen)
            rows = qwen(data)
            if "decode_check" not in data:
                print("Legacy report. Single-query attention was not audited.")
            else:
                print("Masked baseline passed 192 single-query FP64 checks.")
                try:
                    decode_check.validate(data["decode_check"].get("native"), 192)
                except ValueError:
                    print("Unmasked native baseline failed or incomplete. Excluded.")
            check = data.get("prefill_check")
            if check:
                mode = "explicit mask" if check["explicit"] else "implicit causality"
                print(f"{check['chip']} · PyTorch {check['torch']} · {mode} · prefill check passed")
                if qwen_local_only(check):
                    print("Reference comparison requires PyTorch 2.9.1 with implicit causal prefill.")
            else:
                print("Legacy report without a prefill check. Verify native causality on the benchmark Mac.")
            print()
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
