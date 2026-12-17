"""Original single-CUDA-unit activations against PyTorch autograd."""

import json
import sys
import time
from importlib import import_module
from pathlib import Path
from statistics import median
import torch
from torch.nn import functional as F
import metalport
from metalport.compiler import use_compiler

root = Path(".cache/round139/pytorch-loss").resolve()
sys.path.insert(0, str(root))
torch.manual_seed(139)
rows = {}
with (
    use_compiler(),
    metalport.enable("mps", root=root, placement=sys.argv[1]) as state,
    torch.inference_mode(),
):
    for name, ref in [("swish", F.silu), ("hswish", F.hardswish), ("mish", F.mish)]:
        family = name.lstrip("h")
        m = import_module("pytorch_loss." + family)
        lib = getattr(m, family + "_cpp")
        op = (
            getattr(lib, name + "_forward")
            if name == "hswish"
            else getattr(m, name.title() + "V3")().eval()
        )
        back = getattr(lib, name + "_backward")
        for n in (37, 2039, 65539):
            with torch.inference_mode(False), torch.enable_grad():
                x = torch.randn(n, requires_grad=True)
                y = ref(x)
                dy = torch.randn_like(y)
                dx = torch.autograd.grad(y, x, dy)[0]
            a, d = x.detach().to("mps"), dy.to("mps")
            got = op(a)
            grad = back(d, a)
            errors = []
            for test, expected in [(got, y.detach()), (grad, dx)]:
                assert test.is_mps
                torch.testing.assert_close(test.cpu(), expected, atol=3e-6, rtol=3e-6)
                errors.append((test.cpu() - expected).abs().max().item())
            times = []
            for _ in range(3):
                torch.mps.synchronize()
                t = time.perf_counter()
                op(a)
                torch.mps.synchronize()
                times.append((time.perf_counter() - t) * 1000)
            rows[f"{name}-{n}"] = dict(errors=errors, ms=median(times))
    assert state.counts["compiler/llvm_metal"] == 45
    print(json.dumps(dict(rows=rows, counts=dict(state.counts))))
