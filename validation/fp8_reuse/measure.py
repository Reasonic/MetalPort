"""Measure resident FP8 projections against identical single-vector work."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from torch.nn.functional import silu


def digest(tensor):
    return hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    gpu = args.device
    synchronize = getattr(torch, gpu).synchronize
    if gpu == "mps":
        from metalport.packed_linear import BlockFP8Linear

        assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
    weights = {}
    with np.load(args.fixture, allow_pickle=False) as data:
        info = {k: data[k].item() for k in ("model", "revision", "layer", "expert")}
        for k in ("dense", "gate", "up", "down"):
            w = torch.from_numpy(data[k]).view(torch.float8_e4m3fn)
            s = torch.from_numpy(data[k + "_scale"])
            if gpu == "mps":
                weights[k] = BlockFP8Linear(w, s)
            else:
                weights[k] = w.float().to(gpu) * s.to(gpu).repeat_interleave(
                    128, 0
                ).repeat_interleave(128, 1)
        width = data["dense"].shape[1]
    info.update(
        torch=str(torch.__version__),
        device=gpu,
        rounds=args.rounds,
        rows=[],
        fixture=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
    )

    def linear(k, x, reuse):
        if gpu == "cuda":
            return x @ weights[k].T
        return weights[k](x, reuse=reuse)

    def invoke(kind, x, reuse):
        if kind == "dense":
            return linear(kind, x, reuse)
        a = silu(linear("gate", x, reuse)) * linear("up", x, reuse)
        return linear("down", a, reuse)

    outputs = {}
    sizes = (64, 128, 512, 2048) if args.long else (1, 2, 3, 4, 5, 7, 8, 16, 32)
    if args.long:
        info["long"] = True
    for n in sizes:
        # CPU RNG transforms differ across CPU architectures. PCG64 integer
        # draws times an exact power of two give the same FP32 bytes.
        rng = np.random.Generator(np.random.PCG64(8712 + n))
        values = rng.integers(-32768, 32768, (n, width), dtype=np.int32)
        x = torch.from_numpy(values.astype(np.float32) * np.float32(2**-14)).to(gpu)
        for kind in ("dense", "expert"):
            key = f"{kind}_{n}"
            ref = invoke(kind, x, False).cpu()
            assert torch.isfinite(ref).all()
            outputs[key] = ref.numpy()
            row = dict(
                kind=kind, tokens=n, x=digest(x), output=digest(ref), times_ms={}
            )
            info["rows"].append(row)
            if gpu == "cuda":
                continue
            variants = [False, True]
            for v in variants:
                assert digest(invoke(kind, x, v)) == row["output"], (key, v)
                row["times_ms"]["reuse" if v else "control"] = []
            repeats = 1 if args.long else (4 if kind == "dense" else 2)
            for i in range(args.rounds):
                order = variants[i % len(variants) :] + variants[: i % len(variants)]
                for v in order:
                    synchronize()
                    start = time.perf_counter_ns()
                    for _ in range(repeats):
                        y = invoke(kind, x, v)
                    synchronize()
                    ms = (time.perf_counter_ns() - start) / (1e6 * repeats)
                    assert digest(y) == row["output"], (key, i, v)
                    row["times_ms"]["reuse" if v else "control"].append(ms)
            print(
                key,
                {k: round(median(t), 4) for k, t in row["times_ms"].items()},
                flush=True,
            )
    Path(str(args.out) + ".json").write_text(json.dumps(info, indent=2) + "\n")
    np.savez(Path(str(args.out) + ".npz"), **outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("mps", "cuda"))
    parser.add_argument("fixture", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--long", action="store_true")
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(parser.parse_args())
