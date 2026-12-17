"""Original M2M-VFI CuPy script and a bilinear scatter reference."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import json
import torch
import metalport
from metalport.compat import LocalSource
from metalport.compiler import use_compiler

root = Path(".cache/round139/M2M_VFI/Test/model").resolve()
path = root / "softsplat.py"
torch.manual_seed(142)


def check(y, r):
    assert y.is_mps
    torch.testing.assert_close(y.cpu(), r.detach(), atol=3e-5, rtol=3e-5)
    return (y.cpu() - r.detach()).abs().max().item()


with (
    use_compiler(),
    metalport.enable("mps", root=root, placement=sys.argv[1]) as state,
    torch.inference_mode(),
):
    m = ModuleType("interpolate")
    m.__file__ = str(path)
    LocalSource(m.__name__, path, state).exec_module(m)
    rows = []
    for b, c, h, w in [(1, 3, 7, 11), (2, 13, 11, 13)]:
        with torch.inference_mode(False), torch.enable_grad():
            x = torch.randn(b, c, h, w, requires_grad=True)
            metric = torch.rand(b, 1, h, w) + 0.25
            flow = (torch.rand(b, 2, h, w) * 2.4 - 1.2).requires_grad_()
            j, i = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            x0, y0 = (flow + torch.stack([i, j])).unbind(1)

            def scatter(t):
                dest = torch.zeros(b, t.shape[1], h * w)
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
                            .expand(b, t.shape[1], -1)
                        )
                        dest = dest.scatter_add(
                            2, idx, (t * weights[:, None]).flatten(2)
                        )
                return dest.view_as(t)

            expected = {"sum": scatter(x)}
            dy = torch.randn_like(x)
            dx, df = torch.autograd.grad(expected["sum"], (x, flow), dy)
            for name, weight in zip(
                ("avg", "linear", "soft"),
                (torch.ones_like(metric), metric, metric.exp()),
            ):
                expected[name] = scatter(x * weight) / (scatter(weight) + 1e-7)
        a, d, u = [t.detach().to("mps") for t in (x, flow, dy)]
        errors = {
            k: check(
                m.softsplat(a, d, None if k in ("sum", "avg") else metric.to("mps"), k),
                v,
            )
            for k, v in expected.items()
        }
        ctx = SimpleNamespace(
            saved_tensors=(a, d),
            needs_input_grad=(True, True),
            _fwd_used_autocast=False,
            _dtype=torch.float32,
        )
        da, dd = m.softsplat_func.backward(ctx, u)
        errors.update(input_grad=check(da, dx), flow_grad=check(dd, df))
        rows.append(dict(shape=list(x.shape), errors=errors))
    assert state.counts["compiler/llvm_metal"] == 12
    print(json.dumps(dict(rows=rows, counts=dict(state.counts))))
