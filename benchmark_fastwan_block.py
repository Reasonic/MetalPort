"""Replay the first complete 720p denoising block with matched inputs in both modes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from wan_trials import encode, fastwan, mx, release, session, torch
from metalport.mlx_rotary import supported


class Captured(Exception):
    """Return after the input passes the transformer boundary."""


def capture(model, context, cfg):
    shape = (1, 16, 1+(cfg["frames"]+2)//4, cfg["height"]//8, cfg["width"]//8)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(cfg["seed"])).to("mps")
    layer = model.stack.layers[0]
    inputs = []

    def intercept(*args):
        inputs.extend(args)
        raise Captured()

    layer.chunked = intercept
    try:
        with model.predictor(context) as predict:
            predict(noise, torch.tensor(1000, device="mps"))
    except Captured:
        pass
    finally:
        del layer.chunked
    tokens = shape[2] * shape[3] * shape[4] // 4
    if not inputs or inputs[0].shape != (1, tokens, 1536):
        raise ValueError("Unexpected video token grid")
    return layer, inputs


def run():
    if mx.default_device() != mx.gpu or not supported():
        raise RuntimeError("Requires a supported Metal device")
    mx.set_cache_limit(768 << 20)
    source = Path("evidence/performance/fastwan-720p.json")
    record = json.loads(source.read_text())
    cfg = record["settings"]
    context = encode([cfg["prompt"]]).half()
    release()
    net = fastwan(rows=record["query_rows"], head_chunk=cfg["head_chunk"], kv_stride=1)
    layer, inputs = capture(net, context, cfg)

    def measure(fused):
        layer.fused_rotary = fused
        layer.fused_calls = 0
        torch.mps.synchronize()
        mx.synchronize()
        mx.reset_peak_memory()
        start = perf_counter()
        y = layer.chunked(*inputs)
        mx.eval(y)
        mx.synchronize()
        elapsed = perf_counter()-start
        peak = mx.get_peak_memory()
        if layer.fused_calls != (38 if fused else 0):
            raise RuntimeError("Unexpected fused projection count")
        array = np.array(y)
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite block output")
        return dict(seconds=elapsed, peak_mlx_bytes=peak, fused_calls=layer.fused_calls,
                    sha256=hashlib.sha256(array).hexdigest())

    rows = []
    for i in range(5):
        row = {}
        for fused in ((False, True) if i % 2 == 0 else (True, False)):
            name = "fused" if fused else "reference"
            row[name] = measure(fused)
            print(i, name, row[name]["seconds"], flush=True)
        if row["fused"]["sha256"] != row["reference"]["sha256"]:
            raise ValueError("Different block results")
        rows.append(row)
    medians = {key:median(row[key]["seconds"] for row in rows[1:]) for key in rows[0]}
    return dict(input_record=str(source), timestep=1000, layer=0, warmup=rows[0], trials=rows[1:],
                median_seconds=medians, reduction_percent=100*(1-medians["fused"]/medians["reference"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    torch.set_num_threads(4)
    with session("mps"):
        result = run()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["median_seconds"], flush=True)
