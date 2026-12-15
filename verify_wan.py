"""Verify the actual encoded MP4s, including early frames and optional ModelScope baseline."""
import hashlib
import json
from pathlib import Path
import imageio_ffmpeg as ffmpeg
import numpy as np


def check(stem):
    path = Path("outputs",stem+".mp4")
    side = json.loads(path.with_suffix(".json").read_text())
    stream = ffmpeg.read_frames(str(path))
    metadata = next(stream)
    w,h = metadata["size"]
    frames = np.array([np.frombuffer(x,"u1").reshape(h,w,3) for x in stream])
    fps = metadata["fps"]
    cfg = side.get("settings",side)
    if (cfg["frames"]!=len(frames) or cfg["fps"]!=fps or
            [w,h]!=cfg.get("size",[cfg.get("width"),cfg.get("height")])):
        raise ValueError(f"Unexpected dimensions or timing for {stem}")
    delta = np.abs(np.diff(frames.astype("int16"),axis=0)).mean(axis=(1,2,3))
    contrast = frames.std(axis=(1,2)).mean(axis=1)
    distinct = len(set(f.tobytes() for f in frames))
    if contrast.min()<1 or distinct!=len(frames):
        raise ValueError(f"Solid or repeated frame in {stem}")
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frames=len(frames),
                duration_s=len(frames)/fps,distinct=distinct,min_spatial_std=float(contrast.min()),
                resolution=[w,h],fps=fps,mean_delta=float(delta.mean()),min_delta=float(delta.min()),
                first_to_last=float(np.abs(frames[-1].astype('int16')-frames[0]).mean()))


if __name__ == "__main__":
    names = ["wan-waterfall","wan-waterfall-480p"]
    if Path("outputs/waterfall.mp4").exists():
        names.append("waterfall")
    videos = {s:check(s) for s in names}
    print(videos)
    Path("evidence/wan-video-checks.json").write_text(json.dumps(videos,indent=2)+"\n")
