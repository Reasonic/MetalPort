"""Identical feature probes for the old and new MetalPort wheels."""

import json
from pathlib import Path
import sys
import os

import torch
from metalport.compiler import compile_attention
from metalport.runtime import Unsupported
from metalport.benchmark import runtime_info


def attention(kind):
    torch.manual_seed(133)
    q, k, v = [
        torch.randn(1, h, n, 2 * w, device="mps")[..., 1::2]
        for h, n, w in ((4, 9, 32), (2, 33, 32), (2, 33, 24))
    ]

    def scores(s, b, h, i, j):
        return 2.0 * torch.tanh(s / 2.0) - abs(i - j) * 0.07

    op = compile_attention(scores, lambda b, h, i, j: (j <= i + 5) & (i > 0))
    if kind == "sliced":
        with torch.no_grad():
            out = op(q, k, v)
            torch.testing.assert_close(
                out, op(q.contiguous(), k.contiguous(), v.contiguous()), rtol=0, atol=0
            )
        return
    x = [t.contiguous().requires_grad_() for t in (q, k, v)]
    bias = torch.randn(1, 1, 9, 33, device="mps", requires_grad=kind == "bias")
    z = op(*x, mask=bias)
    z.square().sum().backward()
    assert not z[:, :, 0].count_nonzero().item()
    assert all(
        t.grad is not None and t.grad.isfinite().all().item()
        for t in x + [bias]
        if t.requires_grad
    )


if __name__ == "__main__":
    if not __debug__ or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Enable assertions and disable fallback")
    cases = {}
    for name in ["sliced", "backward", "bias"]:
        try:
            attention(name)
        except Unsupported as exc:
            cases[name] = dict(passed=False, reason=str(exc)[:150])
        else:
            cases[name] = dict(passed=True)
    print(cases)
    with Path(sys.argv[1]).open("x") as f:
        json.dump(dict(software=runtime_info(torch), cases=cases), f, indent=2)
        f.write("\n")
