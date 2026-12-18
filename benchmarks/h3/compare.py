"""Validate a matched H3 pair from run.py, comparing decoded samples before MP4."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load(folder, backend):
    path = folder / backend
    stats = json.loads(path.with_suffix(".json").read_text())
    req = stats["request"]
    if stats["backend"] != backend or len(stats["steps_s"]) != req["steps"]:
        raise ValueError(f"Missing {backend} steps")
    arrays = []
    for ext, dtype, shape in [
        ("rgb", "u1", (req["num_frames"], req["height"], req["width"], 3)),
        ("pcm", "<i2", (stats["samples_per_channel"], 2)),
    ]:
        values = np.memmap(path.with_suffix("." + ext), dtype=dtype, mode="r")
        if hashlib.sha256(values).hexdigest() != stats[ext + "_sha256"]:
            raise ValueError(f"{backend} {ext} checksum mismatch")
        arrays.append(values.reshape(shape))
    return stats, *arrays


def compare(folder, original=None, reference=None, previous=None):
    if sum(x is not None for x in (original, reference, previous)) > 1:
        raise ValueError("Choose a single baseline")
    baseline = "previous" if previous is not None else "original" if original is not None else "mlx-serve"
    if baseline == "mlx-serve":
        base, x, a = load(reference or folder, "mlx-serve")
    else:
        base, x, a = load(previous or original, "metalport")
    port, y, b = load(folder, "metalport")
    if base["request"] != port["request"]:
        raise ValueError("Requests differ")
    if baseline != "mlx-serve":
        if base.get("optimized", False) != (previous is not None) or not port.get("optimized", False):
            raise ValueError(f"Expected {baseline} MetalPort followed by optimized MetalPort")
        if any(base[k] != port[k] for k in ("device", "mlx", "tokens", "joint_attention_calls")):
            raise ValueError("Mismatched MetalPort runs")
    if port["joint_attention_calls"] != 50 * port["request"]["steps"]:
        raise ValueError("Incomplete joint attention coverage")
    # Keep the temporary float arrays to a single frame.
    mse = np.mean([np.mean(np.square(u.astype("f4") - v), dtype="f8") for u, v in zip(x, y)])
    overlap = min(len(a), len(b))
    audio_diff = a[:overlap].astype("f8") - b[:overlap]
    result = {
        "request": port["request"],
        "rgb_identical": base["rgb_sha256"] == port["rgb_sha256"],
        "pcm_identical": base["pcm_sha256"] == port["pcm_sha256"],
        "rgb_psnr_db": float(10 * np.log10(255**2 / mse)) if mse else None,
        "audio_overlap_samples_per_channel": overlap,
        "audio_rmse_full_scale": float(np.sqrt(np.mean(audio_diff ** 2)) / 32768),
    }
    for backend, stats in ((baseline, base), ("metalport", port)):
        stages = ["text", "sampling", "video", "audio"]
        if backend == "mlx-serve":
            # MetalPort already includes these in its text and sampling phases.
            stages.extend(["tokenize", "load_dit", "refine"])
        result[backend] = {
            "steps_s": stats["steps_s"],
            "denoise_s": sum(stats["steps_s"]),
            "pipeline_s": sum(stats[k + "_s"] for k in stages),
            "peak_rss_bytes": stats["peak_rss_bytes"],
            "samples_per_channel": stats["samples_per_channel"],
        }
    for key in ("pipeline_s", "denoise_s"):
        numerator = "serve" if baseline == "mlx-serve" else baseline
        result[f"{key}_ratio_{numerator}_over_port"] = result[baseline][key] / result["metalport"][key]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("outputs/h3"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--original", type=Path, help="Folder of the unoptimized MetalPort run")
    group.add_argument("--previous", type=Path, help="Folder of an earlier optimized MetalPort run")
    group.add_argument("--reference", type=Path, help="Use MLX-Serve results from a separate folder")
    args = parser.parse_args()
    print(json.dumps(compare(args.folder, args.original, args.reference, args.previous), indent=2, allow_nan=False))
