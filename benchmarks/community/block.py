"""Profile one real 480p FastWan layer and screen faster alternatives."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_fastwan_block import capture
from wan_trials import encode, fastwan, mx, release, session, torch
import wan_mlx


def run():
    mx.set_cache_limit(768 << 20)
    cfg = json.loads(Path("evidence/performance/fastmetal-paired.json").read_text())["settings"]
    ctx = encode([cfg["prompt"]]).half()
    release()
    model = fastwan(rows=8192, head_chunk=1, kv_stride=1)
    layer, inputs = capture(model, ctx, cfg)
    count = inputs[0].shape[1]
    original = layer.linears
    packed = {name: wan_mlx.Linear(w.params[0], w.bias, bits=8) for name, w in original.items()}
    dense = wan_mlx.full_attention_by_head
    parts = []

    def profile(q, k, v, h):
        mx.eval(q, k, v)
        start = perf_counter()
        y = dense(q, k, v, h)
        mx.eval(y)
        parts.append(perf_counter() - start)
        return y

    def invoke(mode):
        layer.linears = packed if mode == "affine8" else original
        layer.join_queries = mode == "joined"
        args = list(inputs)
        if mode in ("drop_1_in_8", "drop_half"):
            stride = 8 if mode == "drop_1_in_8" else 2
            indices = np.arange(count, dtype=np.int32)
            args[5] = indices[indices % stride != stride - 1]
            args[6] = None
        mx.synchronize()
        start = perf_counter()
        y = layer.chunked(*args)
        mx.eval(y)
        mx.synchronize()
        return y, perf_counter() - start

    names = ["dense", "joined", "affine8", "drop_1_in_8", "drop_half"]
    gold, _ = invoke("dense")
    with patch.object(wan_mlx, "full_attention_by_head", profile):
        _, total = invoke("dense")
    results = {}
    for mode in names:
        y, _ = invoke(mode)
        delta = y.astype(mx.float32) - gold.astype(mx.float32)
        err = (mx.linalg.norm(delta) / mx.linalg.norm(gold.astype(mx.float32))).item()
        results[mode] = dict(relative_l2=err, exact=mx.array_equal(y, gold).item(), seconds=[])
    for i in range(5):
        for mode in names[i:] + names[:i]:
            _, elapsed = invoke(mode)
            results[mode]["seconds"].append(elapsed)
    for record in results.values():
        record["median_s"] = median(record["seconds"])
    return dict(
        chip=torch.backends.mps.get_name(),
        mlx=mx.__version__,
        torch=torch.__version__,
        tokens=count,
        seed=cfg["seed"],
        fused_rotary=layer.fused_rotary,
        instrumented_dense_s=total,
        self_attention_s=sum(parts),
        modes=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new filename")
    torch.set_num_threads(4)
    with session("mps"):
        record = run()
    with args.output.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    print({k: v["median_s"] for k, v in record["modes"].items()})
