"""Dense CPU FP64 oracle for compiled forward, LSE and first derivatives."""

import json
import os
from pathlib import Path
import sys

import torch
from metalport.compiler import compile_attention
from metalport.benchmark import runtime_info


def score(s, b, h, i, j):
    return (
        torch.where(
            (i + j) % 3 == 0, 2.0 * torch.tanh(s / 2.0), s + 0.05 * torch.sin(s)
        )
        - abs(i - j) * 0.07
    )


def visible(b, h, i, j):
    return (i > 0) & (j <= i + 19)


def case(dtype, m, n, d, dv, mode):
    b, h, g = 2, 4, 2
    scale = d**-0.5

    def operand(heads, length, width):
        x = torch.randn(b, length, heads, 2 * width, dtype=dtype).to("mps")
        return x.transpose(1, 2)[..., 1::2].requires_grad_()

    x = [operand(h, m, d), operand(g, n, d), operand(g, n, dv)]
    mask = None
    if mode == "bias":
        mask = torch.randn(1, h, 1, n, device="mps", requires_grad=True)
        x.append(mask)
    if mode == "bool":
        mask = (torch.rand(m, n) > 0.3).to("mps")
    full = mode != "plain"
    f = compile_attention(score if full else None, visible if full else None)
    out, stats = f(*x[:3], mask=mask, scale=scale, aux=True)
    lse = stats[..., 0]
    cpu = [a.detach().cpu().double().requires_grad_() for a in x]
    q, k, v = cpu[:3]
    raw = q @ k.repeat_interleave(h // g, 1).transpose(-1, -2) * scale
    if mode == "bias":
        raw = raw + cpu[3]
    if full:
        i, j = torch.arange(m)[:, None], torch.arange(n)[None, :]
        raw = score(raw, None, None, i, j).masked_fill(
            ~visible(None, None, i, j), -torch.inf
        )
    if mode == "bool":
        raw = raw.masked_fill(~mask.cpu(), -torch.inf)
    active = raw.isfinite().any(-1, keepdim=True)
    safe = torch.where(active, raw, 0.0)
    ref = torch.where(active, safe.softmax(-1), 0.0) @ v.repeat_interleave(h // g, 1)
    norm = torch.where(active, safe.logsumexp(-1, keepdim=True), -torch.inf).squeeze(-1)
    go = torch.randn(ref.shape, dtype=dtype)
    gl = torch.randn(norm.shape)
    grads = torch.autograd.grad((out, lse), x, (go.to("mps"), gl.to("mps")))
    expected = torch.autograd.grad((ref, norm), cpu, (go.double(), gl.double()))
    errors = {}
    for name, a, r in zip(
        ["out", "lse", "q", "k", "v", "bias"],
        [out, lse, *grads],
        [ref, norm, *expected],
    ):
        tol = {torch.float32: 2e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}[a.dtype]
        a = a.detach().cpu().double()
        r = r.detach()
        torch.testing.assert_close(a, r, atol=tol, rtol=tol)
        errors[name] = float((a - r).abs().masked_fill(r.isneginf(), 0).max())
    return dict(dtype=str(dtype), m=m, n=n, d=d, dv=dv, mode=mode, max_abs=errors)


if __name__ == "__main__":
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Disable fallback")
    torch.manual_seed(133)
    results = []
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for dims in [
            (1, 1, 7, 3),
            (17, 127, 32, 64),
            (31, 128, 64, 32),
            (9, 129, 96, 11),
            (13, 257, 128, 128),
            (5, 35, 256, 256),
        ]:
            for mode in ("plain", "bias", "bool"):
                results.append(case(dtype, *dims, mode))
    print(len(results), "passed")
    Path(sys.argv[1]).write_text(
        json.dumps(dict(runtime=runtime_info(torch), seed=133, cases=results), indent=2)
        + "\n"
    )
