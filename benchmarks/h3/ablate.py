"""Isolate lossy H3 experiments from the default renderer. No downloads."""
import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np


def compare(a, b):
    error = b.astype(np.float64) - a
    rms = float(np.sqrt(np.mean(error**2)))
    return dict(identical=np.array_equal(a, b), rmse=rms, max_abs=float(np.max(np.abs(error))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".cache/h3/serve"))
    parser.add_argument("--out", type=Path, default=Path("outputs/h3/experiments"))
    parser.add_argument("--seed", type=int, default=314)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["MLX_ENABLE_TF32"] = "0"
    from metalport.h3 import _Transformer, _text, _sample, _video, _audio, attention, mx
    from metalport.mlx_packed import packed_residual
    from mflux.models.minimax_h3.latent_creator.h3_layout import audio_latent_num_frames, video_latent_num_frames

    width, height, count = 480, 256, 56
    prompt = ("A turquoise kingfisher dives from a low branch into a clear stream. "
              "Water splashes in sunlight. Natural birdsong, one splash, no music.")
    root = args.model
    mx.set_cache_limit(768 << 20)
    # Identical features and random streams for the four sampling runs.
    text = _text(root, prompt)
    mx.eval(text)
    audio_len = audio_latent_num_frames(count)
    frames = video_latent_num_frames(count)
    prefix = text.shape[1] + 2 * audio_len
    frame_size = (height // 32) * (width // 32)
    middle = prefix + frames // 2 * frame_size
    total = prefix + frames * frame_size
    condition = mx.arange(prefix)
    # Each temporal half attends to its own frames and one frame in four
    # from the other half. All text and audio queries still see every key.
    groups = []
    for start, stop in ((prefix, middle), (middle, total)):
        ids = np.arange(prefix, total)
        active = ((ids >= start) & (ids < stop)) | (((ids - prefix) // frame_size) % 4 == 0)
        groups.append((start, stop, mx.concatenate([condition, mx.array(ids[active], mx.int32)])))

    class Sparse(_Transformer):
        def _sdpa(self, q, k, v):
            if q.shape[1] != total:
                return attention(q, k, v)
            parts = [attention(q[:, :prefix], k, v)]
            for lo, hi, keys in groups:
                parts.append(attention(q[:, lo:hi], mx.take(k, keys, axis=1), mx.take(v, keys, axis=1)))
            return mx.concatenate(parts, axis=1)

    class Reuse(_Transformer):
        def __init__(self, *args):
            super().__init__(*args)
            self.cache = {}
            self.step = 0

        def predict(self, *args):
            self.step += 1
            return super().predict(*args)

        def attend(self, name, x, rope=None, residual=None):
            if self.step == 3 and name in self.cache:
                out = self.cache.pop(name)
            else:
                out = super().attend(name, x, rope)
            if self.step == 2 and rope is not None and 21 <= int(name.split(".")[1]) < 29:
                self.cache[name] = out
            return out if residual is None else packed_residual(*residual, out)

    results = dict(width=width, height=height, frames=count, seed=args.seed, prompt=prompt, variants={})
    baseline = None
    for name, cls in (("original", _Transformer), ("optimized", _Transformer),
                      ("narrow_overlap", None), ("sparse", Sparse), ("reuse", Reuse)):
        mx.clear_cache()
        fast = name != "original"
        stats = dict(optimized=fast)
        if cls is not None:
            t = perf_counter()
            video, audio = _sample(root, text, height // 16, width // 16, frames, audio_len, 4,
                                   args.seed, stats, transformer=cls)
            mx.eval(video, audio)
            stats["sampling_s"] = perf_counter() - t
        # The overlap experiment changes only decoding and uses optimized latents.
        gc.collect()
        mx.clear_cache()
        t = perf_counter()
        rgb = _video(root, video, frames, height // 16, width // 16, fast, overlap=32 if cls is None else 64)
        stats["decode_s"] = perf_counter() - t
        pcm = _audio(root, audio, round(count * 32000 / 24))
        if not np.isfinite(pcm).all():
            raise ValueError(f"Nonfinite output in {name}")
        if baseline is None:
            baseline = rgb, pcm
        else:
            stats["rgb"] = compare(baseline[0], rgb)
            stats["audio"] = compare(baseline[1], pcm)
            if stats["rgb"]["rmse"]:
                stats["rgb"]["psnr_db"] = float(20 * np.log10(255 / stats["rgb"]["rmse"]))
        rgb.tofile(args.out / (name + ".rgb"))
        pcm.tofile(args.out / (name + ".f32"))
        results["variants"][name] = stats
        (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(name, stats, flush=True)


if __name__ == "__main__":
    main()
