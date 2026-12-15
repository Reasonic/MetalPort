"""BasicVSR++ 4x offline upscaler for local, constant-frame-rate SDR clips."""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import argparse
from fractions import Fraction
from itertools import islice
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import torch
from torch.nn import functional as F

from basicvsr import load_model
from metalport.runtime import session


def windows(frames, core, context):
    """Yield contiguous windows with left/right context, emitting each center exactly once."""
    if core < 1 or context < 0:
        raise ValueError("Expected positive chunk size and nonnegative context")
    stream = iter(frames)
    history, pending = [], []
    while True:
        pending += list(islice(stream, core+context-len(pending)))
        if not pending:
            return
        count = min(len(pending), core)
        yield history + pending, slice(len(history),len(history)+count)
        history = (history+pending[:count])[-context:] if context else []
        pending = pending[count:]


def read_frames(cap):
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield torch.from_numpy(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).permute(2,0,1)


def encode(args, cap, dest):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < 1000:
        raise ValueError("Cannot determine frame rate")
    stream = read_frames(cap)
    first = next(stream,None)
    if first is None:
        raise ValueError("No decodable frames")
    _,h,w = first.shape
    from itertools import chain
    clips = windows(chain([first],stream),args.chunk,args.context)
    command = ["ffmpeg","-nostdin","-loglevel","error","-n","-f","rawvideo","-pix_fmt","rgb24",
               "-s",f"{4*w}x{4*h}","-framerate",str(Fraction(fps).limit_denominator(100000)),
               "-i","pipe:0","-i",str(args.input.resolve()),"-map","0:v:0","-map","1:a:0?",
               "-c:v","libx264","-preset","fast","-crf","16","-pix_fmt","yuv420p",
               "-c:a","aac","-b:a","192k","-movflags","+faststart",str(dest)]
    model = load_model().to(args.device)
    if args.fast:
        model.optimize()
    elif args.half_reconstruction:
        model.half_reconstruction()
    count = 0
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        try:
            for clip, keep in clips:
                x = torch.stack(clip).to(args.device,dtype=torch.float32)/255
                if min(h,w) < 64:
                    x = F.pad(x,(0,max(0,64-w),0,max(0,64-h)),mode="replicate")
                y = model(x[None],keep=keep)[0,:,:,:4*h,:4*w]
                if not y.isfinite().all().item():
                    raise ValueError("Nonfinite model output")
                data = y.clamp(0,1).mul(255).round().to(torch.uint8).permute(0,2,3,1).cpu()
                proc.stdin.write(data.contiguous().numpy().tobytes())
                count += len(data)
                print(f"Processed {count} frames",flush=True)
                del y, data
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg encoding failed")
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if expected > 0 and count != expected:
        raise ValueError(f"Decoded {count} frames, container reports {expected}. Check for variable rate or damaged input.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--chunk",type=int,default=8,help="frames emitted per window (default 8)")
    parser.add_argument("--context",type=int,default=2,help="extra frames on each side (default 2)")
    parser.add_argument("--device",choices=("mps","cpu"),default="mps")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fast",action="store_true",help="MPS mixed precision and fused Metal operations")
    mode.add_argument("--half-reconstruction",action="store_true")
    args = parser.parse_args()
    if not args.input.is_file() or args.output.suffix.lower() != ".mp4":
        parser.error("Provide an existing local video and a new .mp4 path")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Output must be a new file in an existing directory")
    if (args.fast or args.half_reconstruction) and args.device != "mps":
        parser.error("Reduced precision modes require MPS")
    if not shutil.which("ffmpeg"):
        parser.error("FFmpeg with libx264 is required")
    cap = cv2.VideoCapture(str(args.input.resolve()))
    try:
        with session(args.device), TemporaryDirectory(dir=args.output.parent) as tmp:
            dest = Path(tmp)/"out.mp4"
            encode(args,cap,dest)
            os.link(dest,args.output)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
