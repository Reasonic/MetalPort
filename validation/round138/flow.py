"""FlowNet2 channel normalization and image warping with published wrappers."""

import json
import sys
import torch
import metalport
from pathlib import Path
from importlib import import_module
from metalport.compiler import use_compiler

root = Path(".cache/round138/flownet2-pytorch/networks").resolve()
sys.path.insert(0, str(root))
torch.manual_seed(138)
mode, op = sys.argv[1:]


def error(x, y):
    assert x.is_mps
    torch.testing.assert_close(x.cpu(), y.detach(), rtol=3e-5, atol=3e-5)
    return (x.cpu() - y.detach()).abs().max().item()


with (
    use_compiler(),
    metalport.enable("mps", root=root, placement=mode) as state,
    torch.inference_mode(),
):
    m = import_module(op + "_package." + op)
    rows = []
    for b, c, h, w in [(1, 2, 7, 9), (2, 4, 11, 13)]:
        with torch.inference_mode(False), torch.enable_grad():
            x = torch.randn(b, c, h, w, requires_grad=True)
            delta = (torch.rand(b, 2, h, w) * 2.5 - 1.25).requires_grad_()
            i, j = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            coords = torch.stack((j, i), -1) + delta.permute(0, 2, 3, 1)
            grid = 2 * coords / torch.tensor([w - 1, h - 1]) - 1

            def warp(kind):
                return torch.nn.functional.grid_sample(
                    x, grid, mode=kind, padding_mode="border", align_corners=True
                )

            ref = (
                x.norm(dim=1, keepdim=True) if op == "channelnorm" else warp("bilinear")
            )
            dy = torch.randn_like(ref)
            grads = torch.autograd.grad(
                ref, (x,) if op == "channelnorm" else (x, delta), dy
            )
            nearest = warp("nearest")
        a, d, u = [t.detach().to("mps") for t in (x, delta, dy)]
        ax = torch.zeros_like(a)
        if op == "channelnorm":
            y = m.ChannelNorm()(a)
            fwd = error(y, ref)
            assert m.channelnorm_cuda.backward(a, y, u, ax, 2) == 1
            errs = [fwd, error(ax, grads[0])]
        else:
            y = m.Resample2d()(a, d)
            fwd = error(y, ref)
            nn = error(m.Resample2d(bilinear=False)(a, d), nearest)
            ad = torch.zeros_like(d)
            assert m.resample2d_cuda.backward(a, d, u, ax, ad, 1, True) == 1
            errs = [fwd, nn, error(ax, grads[0]), error(ad, grads[1])]
        rows.append(dict(shape=list(a.shape), errors=errs))
    print(json.dumps(dict(mode=mode, rows=rows, counts=dict(state.counts))))
