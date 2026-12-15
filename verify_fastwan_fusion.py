"""Verify two synchronized FastWan runs, including stored latents and decoded frames."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from compare_wan_mlx import load, pixels


STEPS = ("1000", "757", "522")


def validate_pair(reference, trial):
    for key in ("settings", "model", "attention", "query_rows", "generated_frames", "tokens", "torch", "mlx"):
        if reference[key] != trial[key]:
            raise ValueError(f"Different {key}")
    cfg = trial["settings"]
    frames = 1 + (cfg["frames"] + 2) // 4
    shape = (1, 16, frames, cfg["height"] // 8, cfg["width"] // 8)
    tokens = frames * (cfg["height"] // 16) * (cfg["width"] // 16)
    if (trial["attention"] != "global dense" or trial["tokens"] != tokens
            or trial["generated_frames"] != frames * 4 - 3 or cfg["steps"] != 3
            or cfg.get("kv_stride", 1) != 1 or cfg.get("head_chunk") != 1):
        raise ValueError("Expected three dense steps with one head per call")
    calls = 2 * 30 * math.ceil(tokens / trial["query_rows"])
    if (reference.get("fused_rotary", False) or any(reference.get("fused_calls", {}).values())
            or not trial["fused_rotary"] or trial["fused_calls"] != dict.fromkeys(STEPS, calls)):
        raise ValueError("Expected every query and key to use the candidate only in the trial")
    for data in (reference, trial):
        times = [data["stages"][s]["seconds"] for s in STEPS]
        if (data["resumes"] or data.get("decoder_only") or not all(math.isfinite(t) and t > 0 for t in times)
                or not math.isclose(sum(times), data["denoise_seconds"])
                or not sum(times) < data["total_seconds"] < math.inf):
            raise ValueError("Expected fresh complete runs with valid synchronized timings")
    return shape


def verify(reference_name, trial_name):
    names = (reference_name, trial_name)
    if any(not name or Path(name).name != name or name == ".." for name in names):
        raise ValueError("Expected local output names")
    ref, test = map(load, names)
    shape = validate_pair(ref, test)
    steps = {}
    for t in STEPS:
        tensors = [np.load(Path(".cache/ports", name, t+".npy"), allow_pickle=False) for name in names]
        if not all(z.shape == shape and z.dtype == np.float32 and np.isfinite(z).all() for z in tensors):
            raise ValueError(f"Invalid step {t}")
        a, b = tensors
        hashes = [hashlib.sha256(z.tobytes()).hexdigest() for z in tensors]
        steps[t] = dict(sha256=hashes, identical=hashes[0] == hashes[1], max_abs=float(abs(a-b).max()))
    hashes = []
    for name, report in zip(names, (ref, test)):
        digest = hashlib.sha256(Path("outputs", name+".mp4").read_bytes()).hexdigest()
        if digest != report["encoded"]["sha256"]:
            raise ValueError(f"Video changed after timing for {name}")
        hashes.append(digest)
    streams = [hashlib.sha256(), hashlib.sha256()]
    distinct = [set(), set()]
    count = same = 0
    cfg = ref["settings"]
    for frames in zip(*(pixels(n) for n in names), strict=True):
        count += 1
        for frame, sha, seen in zip(frames, streams, distinct):
            if frame.size != cfg["width"] * cfg["height"] * 3:
                raise ValueError("Unexpected frame size")
            sha.update(frame)
            seen.add(hashlib.sha256(frame).digest())
        same += int(np.array_equal(*frames))
    if count != cfg["frames"] or any(len(seen) != count for seen in distinct):
        raise ValueError("Missing or repeated frames")
    times = {k:[ref[k], test[k]] for k in ("denoise_seconds", "total_seconds")}
    return dict(reference=reference_name, trial=trial_name, times=times,
                reduction_percent={k:100*(a-b)/a for k,(a,b) in times.items()},
                faster=all(b < a for a,b in times.values()), latents=steps,
                fused_calls=test["fused_calls"], mp4_sha256=hashes,
                rgb_sha256=[s.hexdigest() for s in streams], frames=count, identical_frames=same,
                identical=hashes[0] == hashes[1] and same == count and all(r["identical"] for r in steps.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("trial")
    args = parser.parse_args()
    result = verify(args.reference, args.trial)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not (result["faster"] and result["identical"]):
        raise SystemExit(1)
