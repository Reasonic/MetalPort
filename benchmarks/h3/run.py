"""Local MiniMax-H3 paired trial. Use a fresh Python process for each arm."""
import argparse
import base64
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import resource
import socket
import subprocess
from time import perf_counter, sleep

import numpy as np

PROMPT = ("A small wooden sailboat with a bright orange triangular sail rocks gently "
          "on a blue lake in the morning sunshine. The camera stays still. Ripples "
          "spread across the water. Soft sounds of water lapping against wood.")


def reference(binary, model, request, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with log.open("w") as f:
        server = subprocess.Popen(
            [str(binary.resolve()), "--model", str(model.resolve()), "--serve", "--host", "127.0.0.1", "--port", str(port), "--timeout", "7200"],
            env=dict(os.environ, MLX_SERVE_H3_RESIDENT="0"), stdout=f, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                if server.poll() is not None:
                    raise RuntimeError(f"MLX-Serve exited during startup. See {log}")
                conn = HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    conn.request("GET", "/health")
                    if conn.getresponse().status == 200:
                        break
                except OSError:
                    pass
                finally:
                    conn.close()
                sleep(0.5)
            else:
                raise TimeoutError("MLX-Serve startup")
            start = perf_counter()
            conn = HTTPConnection("127.0.0.1", port, timeout=7200)
            conn.request("POST", "/v1/video/generations", json.dumps(request),
                         {"Content-Type": "application/json"})
            res = conn.getresponse()
            body = res.read()
            elapsed = perf_counter() - start
            conn.close()
            if res.status != 200:
                raise RuntimeError((res.status, body[:1024]))
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    stats = reference_timings(log.read_text())
    stats.update(request_s=elapsed, peak_rss_bytes=rss)
    d = json.loads(body)
    if (d["format"], d["fps"], d["audio_format"], d["audio_sample_rate"],
            d["audio_channels"]) != ("rgb8", 24, "pcm_s16le", 32000, 2):
        raise ValueError("Unexpected MLX-Serve media format")
    return base64.b64decode(d["data"]), base64.b64decode(d["audio_data"]), stats


def reference_timings(lines):
    """Parse the separate laps in MLX-Serve's staged FL2VA path."""
    stats = {}
    steps = re.findall(r"step \d+/\d+ sigma [\d.]+ \((\d+) ms\)", lines)
    stats["steps_s"] = [int(x) / 1000 for x in steps]
    for key, pattern in [
        ("tokenize", r"prompt -> \d+ tokens \((\d+) ms"),
        ("text", r"text encoded .*?\((\d+) ms load\+encode"),
        ("load_dit", r"dit loaded in (\d+) ms"),
        ("refine", r"text refined in (\d+) ms"),
        ("sampling", r"sampling done in (\d+) ms"),
        ("video", r"video decoded in (\d+) ms"),
        ("audio", r"audio decoded: .*?\((\d+) ms")
    ]:
        match = re.search(pattern, lines)
        if match:
            stats[key + "_s"] = int(match[1]) / 1000
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("mlx-serve", "metalport"))
    parser.add_argument("--model", type=Path, default=Path(".cache/h3/serve"))
    parser.add_argument("--binary", type=Path, default=Path(".cache/h3/bin/mlx-serve-macos-arm64/mlx-serve"))
    parser.add_argument("--out", type=Path, default=Path("outputs/h3"))
    parser.add_argument("--width", type=int, default=864)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=124)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--optimized", action=argparse.BooleanOptionalAction, default=None,
                        help="Force or disable the MetalPort kernel path. Default uses the validated M5 stack.")
    parser.add_argument("--stock-q4", action="store_true",
                        help="Use stock MLX 4-bit projections while retaining other optimizations")
    parser.add_argument("--previous-dense", action="store_true",
                        help="Restore the previous attention and decoder, retaining Q4 scheduling")
    parser.add_argument("--separate-adapters", action="store_true",
                        help="Disable the fused low-rank projections and RMS modulation")
    parser.add_argument("--queue-blocks", action="store_true",
                        help="Queue four transformer blocks per CPU synchronization")
    args = parser.parse_args()
    if args.backend == "mlx-serve" and (args.optimized is not None or args.stock_q4
                                        or args.previous_dense or args.separate_adapters or args.queue_blocks):
        parser.error("Kernel selection is for MetalPort only")
    if min(args.width, args.height) < 64 or args.width % 32 or args.height % 32:
        parser.error("Both dimensions must be multiples of 32 and at least 64")
    if not 22 <= args.frames <= 345 or args.frames % 17 != 5:
        parser.error("Choose 17n+5 frames from 22 to 345, e.g. 39 or 124")
    if not args.prompt.strip() or not 0 <= args.seed < 2**64 - 1:
        parser.error("Provide a prompt and a nonnegative seed below 2^64-1")
    args.out.mkdir(parents=True, exist_ok=True)
    prefix = args.out / args.backend
    for name in ("audio_vae", "video_vae", "transformer", "text_encoder", "turbo_lora"):
        if not (args.model / (name + ".safetensors")).is_file():
            parser.error(f"Missing {name} in {args.model}")
    req = dict(width=args.width, height=args.height, num_frames=args.frames, seed=args.seed,
               steps=4, prompt=args.prompt, fast=False, turbo=True)
    os.environ["MLX_ENABLE_TF32"] = "0"
    if args.backend == "mlx-serve":
        rgb, pcm, stats = reference(args.binary, args.model, req, prefix.with_suffix(".log"))
    else:
        from metalport.h3 import generate
        rgb, pcm, stats = generate(args.model, optimized=args.optimized, stock_q4=args.stock_q4,
                                   previous_dense=args.previous_dense,
                                   separate_adapters=args.separate_adapters, **req)
        stats["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if len(rgb) != args.width * args.height * args.frames * 3 or abs(len(pcm) / 128000 - args.frames / 24) > .06:
        raise ValueError(f"Unexpected output lengths {len(rgb)}, {len(pcm)}")
    stats.update(backend=args.backend, request=req, rgb_sha256=hashlib.sha256(rgb).hexdigest(),
                 pcm_sha256=hashlib.sha256(pcm).hexdigest(), samples_per_channel=len(pcm) // 4)
    prefix.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)
    prefix.with_suffix(".rgb").write_bytes(rgb)
    prefix.with_suffix(".pcm").write_bytes(pcm)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{args.width}x{args.height}", "-r", "24", "-i", str(prefix.with_suffix(".rgb")),
                    "-f", "s16le", "-ar", "32000", "-ac", "2", "-i", str(prefix.with_suffix(".pcm")),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-c:a", "aac",
                    "-b:a", "192k", "-movflags", "+faststart", str(prefix.with_suffix(".mp4"))], check=True)


if __name__ == "__main__":
    main()
