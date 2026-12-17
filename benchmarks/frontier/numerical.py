"""Execute original KernelBench CUDA extension wrappers against PyTorch CPU."""

import argparse
import json
import os
from pathlib import Path

import torch

import metalport
from benchmarks.cupy.run import reason
from benchmarks.frontier.fetch import CUDA, kernels
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from metalport.extension_ops import load_inline


def recipes(n):
    x = torch.randn(7, n)
    cube = torch.randn(5, 7, n)
    for i in (1, 2):
        yield i, [cube, 1], cube.amin(1)
    yield 11, [x, 1], x.log_softmax(1)
    # The original wrapper uses floor division by 256 without a tail.
    aligned = torch.randn(7, 256 if n == 17 else 512)
    yield 21, [aligned, 1], aligned.log_softmax(1)
    for i in (12, 18, 147):
        yield i, [x, 1], x.cumprod(1)
    yield 19, [x, 0.125], torch.nn.functional.leaky_relu(x, 0.125)
    yield 24, [x], x.sigmoid()
    for i in (34, 38, 60, 145, 148):
        yield i, [x], x.softmax(1)
    for i in (35, 52):
        yield i, ([x] if i == 35 else [x, 1]), x.flip(1).cumsum(1).flip(1)
    yield 41, [x, 0.625], x * 0.625
    yield 120, [cube, 2], cube.mean(2)
    yield 141, [x], x.tanh()
    yield 149, [x], x.log_softmax(1)


def check(i, args, gold, src, state):
    cfg = src["options"]
    (name,) = cfg["functions"]
    mod = load_inline(cpp_sources=src["cpp"], cuda_sources=src["src"], **cfg)
    inputs = [x.to("mps") if torch.is_tensor(x) else x for x in args]
    before = state.counts["compiler/llvm_metal"]
    out = getattr(mod, name)(*inputs)
    calls = state.counts["compiler/llvm_metal"] - before
    assert out.is_mps and calls > 0
    for a, b in zip(args, inputs):
        if torch.is_tensor(a):
            assert torch.equal(a, b.cpu())
    y = out.cpu()
    torch.testing.assert_close(y, gold, atol=3e-5, rtol=3e-5)
    return dict(passed=True, error=float((y - gold).abs().max()), calls=calls)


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
    items = list(kernels())
    data = dict(
        software=runtime_info(torch), implicit_fallback=False, manifest=CUDA, rows=[]
    )
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for n in (17, 131):
            torch.manual_seed(234000 + n)
            for i, x, gold in recipes(n):
                assert not items[i]["known"]
                try:
                    row = check(i, x, gold, items[i], state)
                except Exception as exc:
                    row = dict(passed=False, reason=reason(exc))
                    print(i, x[0].shape[-1], row["reason"])
                data["rows"].append(dict(id=i, n=x[0].shape[-1], **row))
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    args.dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(sum(r["passed"] for r in data["rows"]), len(data["rows"]))
