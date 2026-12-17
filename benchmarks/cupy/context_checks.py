"""Separate launch controls for RawKernel literals requiring caller definitions."""

import argparse
import json
import os
from pathlib import Path

import torch

import metalport
from benchmarks.cupy.run import LOCK, cases, source
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler


def probes(n, t):
    # The host chooses element type, shapes and TOF bin count. Use two
    # explicit configurations without editing the pinned kernel strings.
    x, y = torch.randn(2, t, n), torch.randn(2, t, 9)
    opts = dict(NUM_FEATURES=t, NUM_BATCHES=2, NUM_X=n, NUM_Y=9, DATA_TYPE="float")
    ref = (x.unsqueeze(3) - y.unsqueeze(2)).square().sum(1)
    yield (
        98,
        opts,
        [x, y, torch.zeros_like(ref)],
        2,
        ref,
        (1, (n + 3) // 4, 3),
        (2, 4, 4),
    )

    offsets = torch.randn(t, n)
    idx = torch.randint(5, (n,))
    centers, emission = torch.randn(5, 4), torch.rand(5, 4)
    centers[0, 0] = 1e6
    idx[0] = 0
    weights = (-0.5 * (offsets[:, :, None] - centers[idx]).square()).exp()
    norm = weights.sum(0)
    ref = (weights * torch.where(norm > 0, emission[idx] / norm, 0.0)).sum(-1)
    yield (
        183,
        dict(T_BINS=t),
        [offsets, idx, centers, emission, torch.zeros_like(ref), n, 4, -0.5],
        4,
        ref,
        ((n + 31) // 32,),
        (32,),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if (
        not __debug__
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
    ):
        parser.error("Requires MPS, assertions and fallback disabled")
    rows = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for n, t in [(17, 5), (131, 9)]:
            torch.manual_seed(236000 + n)
            for i, defs, inputs, index, ref, grid, block in probes(n, t):
                c = cases()[i]
                opts = tuple(f"-D{key}={value}" for key, value in defs.items())
                k = cp.RawKernel(source(c), c["name"], options=opts)
                k.compile()
                tensors = [v.to("mps") if torch.is_tensor(v) else v for v in inputs]
                before = state.counts["compiler/llvm_metal"]
                k(
                    grid,
                    block,
                    tuple(cp.asarray(v) if torch.is_tensor(v) else v for v in tensors),
                )
                assert state.counts["compiler/llvm_metal"] == before + 1
                for j, v in enumerate(tensors):
                    if torch.is_tensor(v) and j != index:
                        assert torch.equal(v.cpu(), inputs[j])
                out = tensors[index].cpu()
                torch.testing.assert_close(out, ref, atol=3e-5, rtol=3e-5)
                rows.append(
                    dict(
                        id=i,
                        n=n,
                        options=opts,
                        error=(out - ref).abs().max().item(),
                        passed=True,
                    )
                )
    data = dict(
        software=runtime_info(torch), manifest=LOCK, implicit_fallback=False, rows=rows
    )
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    args.dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(len(rows), "caller-configured checks passed")
