"""Matched resident Q4 projection timings and independent sampled FP64 checks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from metalport.affine_q4 import AffineQ4Linear, AffineQ4Expert
from .weights import Checkpoint, unpack


def to_layer(data):
    w, s, b = map(torch.from_numpy, data)
    return AffineQ4Linear(w, s.view(torch.bfloat16), b.view(torch.bfloat16))


def digest(y):
    return hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest()


def oracle(data, sample):
    x = sample.astype(np.float64)

    def project(key, inputs):
        return inputs @ unpack(data[key]).astype(np.float64).T

    if "dense" in data:
        return project("dense", x)
    g = project("gate", x)
    return project("down", g / (1.0 + np.exp(-g)) * project("up", x))


@torch.inference_mode()
def main(args):
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0" and args.rounds >= 12
    torch.set_num_threads(2)
    ckpt = Checkpoint(args.directory, args.layer)
    results = dict(
        layer=args.layer,
        expert=args.expert,
        torch=str(torch.__version__),
        hashes=ckpt.hashes,
        rows=[],
    )
    for name in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "mlp.switch_mlp"):
        if name.startswith("mlp"):
            packed = {
                k: ckpt.read(f"{name}.{k}_proj", args.expert)
                for k in ("gate", "up", "down")
            }
            op = AffineQ4Expert(*(to_layer(packed[k]) for k in ("gate", "up", "down")))
        else:
            packed = {"dense": ckpt.read(name)}
            op = to_layer(packed["dense"])
        width = next(iter(packed.values()))[0].shape[-1] * 8
        for n in (1, 2, 3, 4, 5, 8, 32, 64, 128, 512, 2048):
            if n > 128 and name.startswith("mlp"):
                continue
            host = ckpt.inputs(n, width)
            sample = np.unique([0, n // 2, n - 1])
            expected = oracle(packed, host[sample])
            x = torch.from_numpy(host).to("mps")
            old = op(x, reuse=False).cpu()
            assert torch.isfinite(old).all()
            diff = np.linalg.norm(old.numpy()[sample] - expected) / np.linalg.norm(
                expected
            )
            assert diff < 1e-5, (name, n, diff)
            ref = digest(old)
            assert digest(op(x, reuse=True)) == ref, (name, n)
            times = [[], []]
            repeat = 5 if n <= 32 else 1
            for i in range(args.rounds):
                for reuse in (False, True) if i % 2 == 0 else (True, False):
                    torch.mps.synchronize()
                    start = time.perf_counter_ns()
                    for _ in range(repeat):
                        y = op(x, reuse=reuse)
                    torch.mps.synchronize()
                    times[reuse].append(
                        (time.perf_counter_ns() - start) / (1e6 * repeat)
                    )
                    assert digest(y) == ref, (name, n, i, reuse)
            assert torch.equal(x.cpu(), torch.from_numpy(host))
            control, test = map(median, times)
            ratios = [100 * (1 - b / a) for a, b in zip(*times, strict=True)]
            saved = median(ratios)
            row = dict(
                name=name,
                n=n,
                width=width,
                output=ref,
                inputs=hashlib.sha256(host).hexdigest(),
                relative_l2=float(diff),
                control_ms=control,
                reuse_ms=test,
                speedup=control / test,
                wins=sum(r > 0 for r in ratios),
                saved=saved,
                mad=median(abs(r - saved) for r in ratios),
                repeat=repeat,
                times_ms=times,
            )
            results["rows"].append(row)
            print(
                name,
                n,
                round(control, 4),
                round(test, 4),
                round(control / test, 2),
                row["wins"],
                flush=True,
            )
        del op
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--expert", type=int, default=17)
    p.add_argument("--rounds", type=int, default=12)
    if not __debug__:
        raise RuntimeError("Assertions required")
    main(p.parse_args())
