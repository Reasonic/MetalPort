"""Bidirectional visual recurrent mixing against dense CPU attention."""

import sys
import json
import torch
import time
import metalport
from pathlib import Path
from metalport.compiler import use_compiler
from metalport.extension_ops import load

root = Path(
    ".cache/round139/Vision-RWKV/classification/mmcls_custom/models/backbones/cuda"
).resolve()
torch.manual_seed(140)
rows = []
with (
    use_compiler(),
    metalport.enable("mps", root=root, placement=sys.argv[1]) as state,
    torch.inference_mode(),
):
    op = load(
        "wkv",
        [str(root / "wkv_op.cpp"), str(root / "wkv_cuda.cu")],
        extra_cuda_cflags=["-DTmax=256"],
    )
    for b, t, c in [(1, 32, 16), (2, 64, 32), (1, 128, 64)]:
        with torch.inference_mode(False), torch.enable_grad():
            w = torch.rand(c) * 0.01
            u = torch.randn(c) * 0.1
            k, v = torch.randn(2, b, t, c)
            for x in (w, u, k, v):
                x.requires_grad_()
            q = torch.arange(t)
            # Expand the original two-sided recurrence into a dense signed weight matrix.
            # At a tile boundary both sides have full-distance decay. Subsequent left
            # updates insert the preceding key without decay. Right updates remove
            # the new diagonal with exp(w), leaving a small signed residual.
            delta = (q[:, None] - q)[..., None]
            start = (q // (t // 32) * (t // 32))[:, None, None]
            j = q[None, :, None]
            logk = k[:, None]
            ordinary = logk - w * delta.abs()
            base = torch.where((j >= start) & (delta > 0), ordinary + w, ordinary)
            residual = (j > start) & (delta >= 0)
            weights = torch.where(delta == 0, logk + u, base).exp()
            weights = weights + residual * (logk + w * delta).exp() * (1 - w.exp())
            hi = torch.maximum(
                base, torch.where(residual, logk + w * (delta + 1), base)
            ).amax(2)
            eps = 1e-6 * torch.maximum(hi, k + u).detach().exp()
            denom = weights.sum(2) + eps
            y = (weights * v[:, None]).sum(2) / denom
            dy = torch.randn_like(y)
            grads = torch.autograd.grad(y, (w, u, k, v), dy)
            # The published k/v backward kernel uses distance minus one on both
            # sides. Compare it separately to autograd on the actual forward.
            influence = (
                (logk + torch.where(delta == 0, u, -w * (delta.abs() - 1))).exp()
                * dy[:, :, None]
                / denom[:, :, None]
            )
            gk = (influence * (v[:, None] - y[:, :, None])).sum(1)
            gv = influence.sum(1)
            discrepancy = max(
                (a - b0).abs().max().item() for a, b0 in zip(grads[2:], (gk, gv))
            )
            grads = (*grads[:2], gk, gv)
        args = [x.detach().to("mps") for x in (w, u, k, v)]
        out = torch.zeros_like(args[-1])
        op.forward(b, t, c, *args, out)
        torch.mps.synchronize()
        start = time.perf_counter()
        op.forward(b, t, c, *args, out)
        torch.mps.synchronize()
        ms = (time.perf_counter() - start) * 1000
        gs = [torch.zeros(b, c, device="mps") for _ in range(2)] + [
            torch.zeros_like(out) for _ in range(2)
        ]
        op.backward(b, t, c, *args, dy.to("mps"), *gs)
        err = []
        for a, r in zip(
            (out, gs[0].sum(0), gs[1].sum(0), *gs[2:]), (y, *grads), strict=True
        ):
            assert a.is_mps
            err.append((a.cpu() - r.detach()).abs().max().item())
            torch.testing.assert_close(
                a.cpu(), r.detach(), atol=1e-4 if len(err) == 2 else 5e-6, rtol=2e-6
            )
        rows.append(
            dict(shape=[b, t, c], errors=err, ms=ms, upstream_gradient_gap=discrepancy)
        )
    assert state.counts["compiler/llvm_metal"] == 9
    from metalport.runtime import Unsupported
    from metalport.compiler.project import resolve_project

    newer = root.parent / "cuda_new"
    op = resolve_project([newer / "bi_wkv.cpp", newer / "bi_wkv_kernel.cu"], {})
    try:
        op.bi_wkv_forward(*args)
    except Unsupported as exc:
        assert "invalid or divergent shuffle" in str(exc)
    else:
        raise AssertionError("Divergent full-mask shuffle was accepted")
    backward = op.bi_wkv_backward(*args, dy.to("mps"))
    errors = []
    for a, r in zip(backward, grads, strict=True):
        errors.append((a.cpu() - r.detach()).abs().max().item())
        torch.testing.assert_close(
            a.cpu(), r.detach(), atol=1e-4 if len(errors) == 1 else 5e-6, rtol=2e-6
        )
    assert state.counts["compiler/packed_sizes"] == 1
    print(
        json.dumps(
            dict(
                rows=rows,
                counts=dict(state.counts),
                divergent_forward="rejected",
                packed_backward=errors,
            )
        )
    )
