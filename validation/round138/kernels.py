"""Direct unedited kernel imports and independent PyTorch controls."""

import json
import sys
import torch
import metalport
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from importlib import import_module
from metalport.compiler import compile_triton, use_compiler

root = Path(".cache/round138").resolve()


def error(y, ref):
    assert y.is_mps
    torch.testing.assert_close(y.cpu(), ref, atol=2e-5, rtol=2e-5)
    return (y.cpu() - ref).abs().max().item()


def reference(x, weight, a, z, d):
    b, _, h, w = weight.shape
    k = int(weight.size(1) ** 0.5)
    pad = (k - 1) * d
    row, col = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    taps = torch.arange(k * k)[:, None, None]
    i = row + (taps // k) * d + a.int()
    j = col + (taps % k) * d + z.int()
    ref = torch.zeros(b, 3, h, w)
    for u in (0, 1):
        for v in (0, 1):
            index = (i + u).clamp(0, h + pad - 1) * (w + pad) + (j + v).clamp(
                0, w + pad - 1
            )
            gathered = (
                x.flatten(2)
                .gather(2, index.flatten(1)[:, None].expand(-1, 3, -1))
                .view(b, 3, k * k, h, w)
            )
            coef = (
                weight
                * (a.frac() if u else 1 - a.frac())
                * (z.frac() if v else 1 - z.frac())
            )
            ref += (gathered * coef[:, None]).sum(2)
    return ref


def adacof():
    p = root / "AdaCoF-pytorch"
    sys.path.insert(0, str(p))
    with use_compiler(), metalport.enable("mps", root=p) as state:
        m = import_module("cupy_module.adacof")
        errors = []
        for b, k, d in [(1, 3, 1), (2, 5, 2)]:
            h, w = 9, 12
            pad = (k - 1) * d
            x = torch.randn(b, 3, h + pad, w + pad)
            weight, a, z = torch.randn(3, b, k * k, h, w)
            weight = weight.softmax(1)
            y = m.FunctionAdaCoF.apply(*(t.to("mps") for t in (x, weight, a, z)), d)
            ref = reference(x, weight, a, z, d)
            errors.append(error(y, ref))
        net = (
            import_module("models.adacofnet")
            .make_model(SimpleNamespace(kernel_size=5, dilation=1))
            .eval()
        )

        def cpu(x, w, a, z, d):
            return reference(x.cpu(), w.cpu(), a.cpu(), z.cpu(), d).to("mps")

        frames = torch.rand(2, 1, 3, 57, 73, device="mps")
        got = net(*frames)
        with patch.object(net, "moduleAdaCoF", cpu):
            control = net(*frames)
        assert state.counts["cupy/resident_mixed"] == 4 and got.shape == frames[0].shape
        return dict(
            errors=errors,
            frame=error(got, control.cpu()),
            params=sum(t.numel() for t in net.parameters()),
            counts=dict(state.counts),
        )


def liger(name):
    file = "geglu" if "geglu" in name else "swiglu"
    op = compile_triton(
        root / f"Liger-Kernel/src/liger_kernel/ops/{file}.py",
        name,
        command=sys.argv[2:],
    )
    errors = []
    for rows, cols in [(3, 47), (7, 97)]:
        a, b = torch.randn(2, rows, cols + 6)
        y = torch.zeros_like(a, device="mps")
        tiled = "tiled" in name
        block = 32 if tiled else 128
        grid = (rows, (cols + block - 1) // block) if tiled else (rows,)
        args = (a.to("mps"), b.to("mps"), y, cols + 6)
        if file == "geglu":
            ref = torch.nn.functional.gelu(a, approximate="tanh") * b
        else:
            args += (1.25,)
            ref = torch.nn.functional.silu(a * 1.25) * b
        op[grid](*args, cols, block)
        ref[:, cols:] = 0
        errors.append(error(y, ref))
    return dict(errors=errors)


torch.manual_seed(138)
with torch.inference_mode():
    name = sys.argv[1]
    print(json.dumps({name: adacof() if name == "AdaCoF" else liger(name)}))
