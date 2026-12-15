"""Verify the delivered movie and calculate rates from the synchronized run."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import imageio_ffmpeg as ffmpeg
import numpy as np


def analyze(path):
    data = json.loads(path.with_suffix(".json").read_text())
    info = json.loads(subprocess.check_output([
        "ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,duration,nb_frames,pix_fmt",
        "-of","json",str(path)]))["streams"][0]
    if (info["width"],info["height"],int(info["nb_frames"]),Fraction(info["avg_frame_rate"]),
        float(info["duration"])) != (1280,720,160,16,10.0):
        raise ValueError(info)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=data["encoded"]["sha256"]:
        raise ValueError("Clip changed after timing")
    stream = ffmpeg.read_frames(str(path))
    next(stream)
    seen,stats = set(),[]
    prev = None
    for i,raw in enumerate(stream):
        rgb = np.frombuffer(raw,"u1").reshape(720,1280,3)
        seen.add(hashlib.sha256(raw).hexdigest())
        if i%16==0:
            stats.append({"second":i//16,"deltas":[],"spatial_std":[]})
        s = stats[-1]
        s["spatial_std"].append(float(rgb[::8,::8].std(axis=(0,1)).mean()))
        if prev is not None:
            s["deltas"].append(float(np.abs(rgb.astype("int16")-prev).mean()))
        prev = rgb
    if len(seen)!=160 or i!=159:
        raise ValueError("Frame count or uniqueness failed")
    for s in stats:
        vals = s.pop("deltas")
        s["min_contrast"]=min(s.pop("spatial_std"))
        s.update(mean_rgb_change=float(np.mean(vals)),max_rgb_change=max(vals),min_rgb_change=min(vals))
    duration = data["total_seconds"]
    peaks = {k:max(stage[k] for stage in data["stages"].values())/1e9
             for k in ("mlx_peak_bytes","driver_bytes","process_maxrss_bytes")}
    return dict(file=str(path),stream=info,distinct=len(seen),seconds=duration,
                seconds_per_output_second=duration/10,seconds_per_delivered_frame=duration/160,
                delivered_fps=160/duration,denoise_fraction=data["denoise_seconds"]/duration,
                peaks_decimal_GB=peaks,per_second=stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",nargs="?",type=Path,default=Path("outputs/fastwan-sailboat-720p-10s.mp4"))
    path=parser.parse_args().path
    report=analyze(path)
    Path("evidence",path.stem+".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report)
