"""Check saved tensors and multi-step attention training on MPS."""

import json
import os
from pathlib import Path
import sys

import torch
from metalport.benchmark import runtime_info
from metalport.compiler import compile_attention


def modify(s, b, h, i, j):
    return (
        s / (1.0 + 0.03 * torch.abs(s))
        + torch.cos(s) * 0.08
        - torch.exp(-torch.abs(s)) * 0.1
    )


def causal(b, h, i, j):
    return i >= j


def reference(q, k, v):
    scores = modify(q @ k.mT * (q.size(-1) ** -0.5), None, None, None, None)
    pos = torch.arange(q.size(-2))
    scores = scores.masked_fill(pos[:, None] < pos, -torch.inf)
    return scores.softmax(-1) @ v, scores.logsumexp(-1)


def saved_bytes(f, n):
    x = [torch.randn(1, 4, n, 32, device="mps", requires_grad=True) for _ in range(3)]
    saved = []

    def pack(t):
        saved.append(t.nbytes)
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = f(*x)
    out.sum().backward()
    if (
        len(saved) != 5
        or sum(saved) != sum(t.nbytes for t in x) + out.nbytes + 4 * n * 3 * 4
    ):
        raise AssertionError(saved)
    return dict(length=n, saved_bytes=sum(saved), dense_logits_bytes=4 * n * n * 4)


def train(f):
    cpu = (torch.randn(32, 96) * 0.14).double().requires_grad_()
    device = cpu.detach().float().to("mps").requires_grad_()
    optimizers = [torch.optim.SGD([w], lr=0.02) for w in (cpu, device)]
    rows = []
    for step in range(3):
        src = torch.randn(2, 3, 133, 32)
        losses = []
        for w, optimizer in zip((cpu, device), optimizers):
            optimizer.zero_grad()
            qkv = (src.to(w) @ w).chunk(3, -1)
            if w.is_mps:
                out, stats = f(*qkv, aux=True)
                norm = stats[..., 0]
            else:
                out, norm = reference(*qkv)
            loss = (
                norm.mean() if step == 0 else (out.square().mean() + 0.1 * norm.mean())
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        errors = {}
        for key, m, r in [
            ("weights", device, cpu),
            ("gradient", device.grad, cpu.grad),
            ("loss", torch.tensor(losses[1]), torch.tensor(losses[0])),
        ]:
            diff = m.detach().cpu().double()
            torch.testing.assert_close(
                diff, r.detach().double(), rtol=2.0e-5, atol=2.0e-6
            )
            errors[key] = float((diff - r.detach()).abs().max())
        rows.append(dict(step=step, max_abs=errors))
    return rows


if __name__ == "__main__":
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Disable fallback")
    torch.manual_seed(133)
    f = compile_attention(modify, causal)
    result = dict(
        runtime=runtime_info(torch),
        seed=133,
        steps=train(f),
        saved=[saved_bytes(f, n) for n in (512, 1024, 2048)],
    )
    print(result)
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
