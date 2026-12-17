"""Additional execution controls for formerly rejected KernelBench host wrappers."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

import metalport
from benchmarks.cupy.run import reason
from benchmarks.frontier.numerical import CUDA, check, kernels
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler


def inputs(n):
    x = torch.randn(3, 4, n)
    for i, ref in [
        (27, x.sum(1, keepdim=True)),
        (48, x.amax(1)),
        (79, x.mean(1)),
        (95, x.amin(1)),
        (97, x.cumprod(1)),
        (104, x.mean(1)),
        (134, x.argmax(1)),
        (159, x.sum(1, keepdim=True)),
        (161, x.amin(1)),
    ]:
        yield i, [x, 1], ref
    yield 139, [x], x.argmax(-1)
    mat = x[0]
    for i in (6, 9, 26, 85):
        yield i, [mat], mat / mat.norm()
    yield 119, [mat, 1], mat.flip(1).cumsum(1).flip(1)
    img = torch.randn(2, 3, 4, n)
    yield 16, [img, 1.0e-5], F.instance_norm(img)
    yield 49, [img], img / img.norm()
    yield (
        61,
        [img, 3, 1.0e-5],
        img / (img.square().mean(1, keepdim=True) + 1.0e-5).sqrt(),
    )
    w = torch.randn(3, 2, 3, 3)
    ref = F.conv_transpose2d(img, w, stride=(2, 1), padding=(1, 0))
    # Entry 0 omits the stride remainder check. Test the supported unit
    # stride and retain the non-unit-stride discrepancy in the report.
    yield (
        0,
        [img, w, (1, 1), (1, 0), (0, 0), (1, 1), 1],
        F.conv_transpose2d(img, w, padding=(1, 0)),
    )
    yield 152, [img, w, (2, 1), (1, 0)], ref
    volume = torch.randn(1, 2, 5, 6, n)
    yield 82, [volume, 3, 2, 1, 1, False], F.max_pool3d(volume, 3, 2, 1)
    w = torch.randn(2, 4, 3)
    bias = torch.randn(2) if n == 11 else None
    yield 103, [x, w, bias, 1, 1], F.conv1d(x, w, bias)
    yield (
        15,
        [x, w.transpose(0, 1).contiguous(), bias, 1, 1, 1, n],
        F.conv_transpose1d(x, w.transpose(0, 1), bias, padding=1),
    )
    w = torch.randn(3, 1, 3, 1)
    bias = torch.randn(3) if n == 11 else None
    yield (
        45,
        [img, w, bias, 3, 1, 1, 1],
        F.conv2d(img, w, bias, padding=(1, 0), groups=3),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    if (
        not __debug__
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
    ):
        p.error("Requires MPS without fallback and with assertions")
    items = list(kernels())
    data = dict(
        software=runtime_info(torch), manifest=CUDA, implicit_fallback=False, rows=[]
    )
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for n in (11, 31):
            torch.manual_seed(235000 + n)
            for i, a, ref in inputs(n):
                try:
                    row = check(i, a, ref, items[i], state)
                except Exception as exc:
                    row = dict(passed=False, reason=reason(exc))
                    print(i, n, row["reason"], flush=True)
                data["rows"].append(dict(id=i, n=n, **row))
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    args.dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(sum(x["passed"] for x in data["rows"]), len(data["rows"]))
