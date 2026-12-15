"""Compare matched MPS and MLX timing records, decoded RGB frames and saved latents."""
from pathlib import Path
import json
import math
from statistics import median

import imageio_ffmpeg as ffmpeg
import numpy as np
from verify_wan import check


def load(stem):
    return json.loads(Path("outputs",stem+".json").read_text())


def pixels(stem):
    stream = ffmpeg.read_frames(str(Path("outputs",stem+".mp4")))
    next(stream)
    for frame in stream:
        yield np.frombuffer(frame,"u1")


def rgb_error(original, trial):
    mse = [np.mean(np.square(x.astype("float32")-y),dtype="float64")
           for x,y in zip(pixels(original),pixels(trial),strict=True)]
    return dict(rgb_psnr_db=10*math.log10(255**2/np.mean(mse)) if any(mse) else None,
                identical_rgb=not any(mse))


def compare(original, trial, warm=False, decoder="window32"):
    ref, test = load(original),load(trial)
    expected = {**ref["settings"], "decoder":decoder}
    for key,value in expected.items():
        if key not in ("output","repeat","backend") and test["settings"][key] != value:
            raise ValueError(f"Unmatched {key} in {trial}")
    if (ref["settings"].get("backend","mps") != "mps" or ref.get("cache_hits")
            or test["settings"]["backend"] != "mlx" or ref["model"] != test["model"]
            or test["cache_hits"] != (["prompt","transformer","decoder"] if warm else [])):
        raise ValueError("Unexpected backend or cache state")
    for name,r in ((original,ref),(trial,test)):
        t = r["step_seconds"]
        if (r["settings"]["resume"] or r["fallback"] or r["device"] != "mps"
                or len(t) != r["settings"]["steps"]
                or not all(math.isfinite(n) and n>0 for n in t)
                or not sum(t) <= r["stages"]["denoise"]["seconds"] <= r["total_seconds"]):
            raise ValueError(f"Incomplete run in {name}")
    check(original)
    checked = check(trial)
    row = dict(reference=original,seconds=test["total_seconds"],reference_seconds=ref["total_seconds"],
               speedup=ref["total_seconds"]/test["total_seconds"],
               denoise_speedup=ref["stages"]["denoise"]["seconds"]/test["stages"]["denoise"]["seconds"],
               median_step_s=median(test["step_seconds"]),encoded=checked,
               **rgb_error(original,trial))
    if expected["save_latents"]:
        a,b = (np.load(Path("outputs",s+".npy"),allow_pickle=False) for s in (original,trial))
        if a.shape != b.shape or not np.isfinite(b).all():
            raise ValueError("Incompatible latents")
        row["final_latent_relative_l2"] = float(np.linalg.norm(a-b)/np.linalg.norm(a))
    return row


if __name__ == "__main__":
    results = {
        "wan-fox-mlx": compare("wan-fox-320p","wan-fox-mlx"),
        "wan-fox-mlx-repeat2": compare("wan-fox-320p","wan-fox-mlx-repeat2",warm=True),
        "wan-lighthouse-mlx": compare("wan-lighthouse-480p","wan-lighthouse-mlx"),
    }
    results["repeat_identical_rgb"] = rgb_error("wan-fox-mlx","wan-fox-mlx-repeat2")["identical_rgb"]
    if Path("outputs/wan-fox-mlx16.mp4").exists():
        for suffix in ("","-repeat2"):
            name = "wan-fox-mlx16"+suffix
            results[name] = compare("wan-fox-320p",name,warm=bool(suffix),decoder="window16")
            results[name]["versus_fp32_decoder"] = rgb_error("wan-fox-mlx",name)
    if Path("outputs/wan-lighthouse-mlx16.mp4").exists():
        base, trial = "wan-lighthouse-mlx","wan-lighthouse-mlx16"
        replay = load(trial)
        if (not replay["settings"]["resume"] or replay["settings"]["decoder"] != "window16"
                or not np.array_equal(np.load(f"outputs/{base}.npy"),np.load(f"outputs/{trial}.npy"))):
            raise ValueError("Expected a decoder-only replay on identical latents")
        results[trial] = dict(encoded=check(trial),decoder_only=True,
                              load_and_decode_s=replay["stages"]["load_and_decode"]["seconds"],
                              reference_load_and_decode_s=load(base)["stages"]["load_and_decode"]["seconds"],
                              **rgb_error(base,trial))
    text = json.dumps(results,indent=2,allow_nan=False)
    print(text)
    Path("evidence/wan-mlx-clips.json").write_text(text+"\n")
