"""Short, local ModelScope text-to-video trial using standard PyTorch MPS."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/".cache/t2v-env"))

import numpy as np
import torch
import imageio_ffmpeg as ffmpeg
from diffusers import TextToVideoSDPipeline, DPMSolverMultistepScheduler
from metalport.runtime import session


def write_video(path, frames, fps):
    path.parent.mkdir(exist_ok=True, parents=True)
    writer = ffmpeg.write_frames(str(path), frames.shape[1:3][::-1], fps=fps, codec="libx264",
                                 quality=8, output_params=["-movflags", "+faststart"])
    writer.send(None)
    try:
        for f in frames:
            writer.send(f.tobytes())
    finally:
        writer.close()
    reader = ffmpeg.read_frames(str(path))
    meta = next(reader)
    count = sum(1 for _ in reader)
    if count != len(frames) or meta["size"] != frames.shape[1:3][::-1]:
        raise RuntimeError("Encoded frame count or size mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--frames", type=int, default=16)
    args = parser.parse_args()
    if args.steps < 1 or not 2 <= args.frames <= 24 or args.output.suffix != ".mp4":
        parser.error("Use a positive step count, 2–24 frames and .mp4 output")
    with session("mps"):
        def now():
            torch.mps.synchronize()
            return perf_counter()
        start = now()
        pipe = TextToVideoSDPipeline.from_pretrained(
            str(ROOT/".cache/t2v"), torch_dtype=torch.float16, variant="fp16",
            use_safetensors=True, local_files_only=True).to("mps")
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.vae.float()
        ready = now()
        latent = pipe(args.prompt, height=256, width=256, num_frames=args.frames,
                      generator=torch.Generator().manual_seed(args.seed), guidance_scale=9.,
                      num_inference_steps=args.steps, output_type="latent").frames
        denoised = now()
        if not latent.isfinite().all().item():
            raise ValueError("Nonfinite latents")
        z = latent[0].permute(1,0,2,3).float() / pipe.vae.config.scaling_factor
        frames = torch.cat([pipe.vae.decode(chunk).sample for chunk in z.split(4)])
        decoded = now()
        if not frames.isfinite().all().item():
            raise ValueError("Nonfinite pixels")
        pixels = frames.permute(0,2,3,1).float().cpu().numpy()
        rgb = np.round(np.clip((pixels+1)*127.5, 0, 255)).astype(np.uint8)
        change = float(abs(np.diff(rgb.astype(np.float32), axis=0)).mean())
        if change == 0 or rgb.std() < 1:
            raise ValueError("No motion or contrast")
        write_video(args.output, rgb, 8)
        report = dict(model="ali-vilab/text-to-video-ms-1.7b", prompt=args.prompt,
                      seed=args.seed, steps=args.steps, frames=args.frames, fps=8,
                      size=[256,256], torch=torch.__version__, device="mps", automatic_fallback=False,
                      load_s=ready-start, encode_and_denoise_s=denoised-ready, decode_s=decoded-denoised,
                      mean_frame_delta_255=change, total_including_export_check_s=now()-start)
        print(report)
        args.output.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
