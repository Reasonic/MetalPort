"""Full M2M-PWC graph. Only the reference pass substitutes the two CUDA ops."""

from pathlib import Path
from unittest.mock import patch
import sys
import torch
import json
import metalport
from metalport.compiler import use_compiler


def cost(a, b):
    n, c, h, w = a.shape
    patches = torch.nn.functional.unfold(b.cpu(), 9, padding=4).view(n, c, 81, h, w)
    return (a.cpu()[:, :, None] - patches).abs().mean(1).to("mps")


def splat(x, d):
    b, c, h, w = x.shape
    t = x.cpu()
    j, i = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    x0, y0 = (d.cpu() + torch.stack([i, j])).unbind(1)
    dest = torch.zeros(b, c, h * w)
    for u in [x0.floor(), x0.floor() + 1]:
        for v in [y0.floor(), y0.floor() + 1]:
            weights = (
                (1 - (x0 - u).abs())
                * (1 - (y0 - v).abs())
                * ((u >= 0) & (u < w) & (v >= 0) & (v < h))
            )
            idx = (
                (v * w + u)
                .clamp(0, h * w - 1)
                .long()
                .flatten(1)[:, None]
                .expand(b, c, -1)
            )
            dest.scatter_add_(2, idx, (t * weights[:, None]).flatten(2))
    return dest.view_as(t).to("mps")


root = Path(".cache/round139/M2M_VFI/Test").resolve()
sys.path.insert(0, str(root))
torch.manual_seed(142)
with (
    use_compiler(),
    metalport.enable("mps", root=root, placement=sys.argv[1]) as state,
    torch.inference_mode(),
):
    from model import m2m, costvol, softsplat

    model = m2m.M2M_PWC().eval().to("mps")
    frames = torch.rand(2, 1, 3, 113, 125).to("mps")
    times = [torch.full((1, 1, 1, 1), t, device="mps") for t in (0.25, 0.5)]
    got = model(*frames, times)
    with (
        patch.object(costvol.costvol_func, "apply", cost),
        patch.object(softsplat.softsplat_func, "apply", splat),
    ):
        ref = model(*frames, times)
    errors = []
    for x, y in zip(got, ref, strict=True):
        assert x.is_mps and x.shape == frames[0].shape
        torch.testing.assert_close(x.cpu(), y.cpu(), atol=1e-4, rtol=1e-4)
        errors.append((x - y).abs().max().item())
    assert len(errors) == 2 and state.counts["compiler/llvm_metal"] == 26
    print(
        json.dumps(
            dict(
                params=sum(p.numel() for p in model.parameters()),
                errors=errors,
                counts=dict(state.counts),
            )
        )
    )
