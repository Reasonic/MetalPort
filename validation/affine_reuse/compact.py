"""Compare compact tiles to existing reuse on the same resident Q4 buffers."""

from argparse import ArgumentParser
from copy import copy
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time

import torch

from .measure import AffineQ4Expert, Checkpoint, digest, to_layer


def variants(c, name, expert):
    def pair(key, index=None):
        a = to_layer(c.read(key, index))
        b = copy(a)  # All weight tensors remain shared.
        b.compact = True
        return a, b

    if name != "mlp.switch_mlp":
        return pair(name)
    pairs = [pair(f"{name}.{key}_proj", expert) for key in ("gate", "up", "down")]
    return tuple(AffineQ4Expert(*parts) for parts in zip(*pairs, strict=True))


@torch.inference_mode()
def main(args):
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    torch.set_num_threads(2)
    c = Checkpoint(args.directory, args.layer)
    results = dict(
        layer=args.layer,
        expert=args.expert,
        torch=str(torch.__version__),
        hashes=c.hashes,
        rows=[],
        baseline="reuse",
        candidate="compact",
    )
    for name in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "mlp.switch_mlp"):
        ops = variants(c, name, args.expert)
        width = (
            ops[0].gate.in_features if name.startswith("mlp") else ops[0].in_features
        )
        sizes = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 32, 64)
        if not name.startswith("mlp"):
            sizes += (512, 2048)
        for n in sizes:
            host = c.inputs(n, width)
            x = torch.from_numpy(host).to("mps")
            ref = ops[0](x)
            assert torch.isfinite(ref).all()
            key = digest(ref)
            for op in ops:
                assert digest(op(x, reuse=True)) == key
            times = [[], []]
            repeat = 10 if n < 32 else 3 if n <= 64 else 1
            for i in range(16):
                for j in (0, 1) if i % 2 == 0 else (1, 0):
                    op = ops[j]
                    torch.mps.synchronize()
                    start = time.perf_counter_ns()
                    for _ in range(repeat):
                        y = op(x, reuse=True)
                    torch.mps.synchronize()
                    times[j].append((time.perf_counter_ns() - start) / (repeat * 1e6))
                    assert digest(y) == key
            assert torch.equal(x.cpu(), torch.from_numpy(host))
            base, trial = map(median, times)
            wins = sum(b < a for a, b in zip(*times, strict=True))
            results["rows"].append(
                dict(
                    name=name,
                    n=n,
                    width=width,
                    inputs=hashlib.sha256(host).hexdigest(),
                    output=key,
                    times_ms=times,
                    repeat=repeat,
                    reuse_ms=base,
                    compact_ms=trial,
                    speedup=base / trial,
                    wins=wins,
                )
            )
            print(
                name,
                n,
                round(base, 4),
                round(trial, 4),
                round(base / trial, 3),
                wins,
                flush=True,
            )
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--expert", type=int, required=True)
    main(p.parse_args())
