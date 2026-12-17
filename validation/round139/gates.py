"""Check both in-place gradients including the inactive row tail."""

from pathlib import Path
import sys
import torch
import json
import metalport
from metalport.compiler import compile_triton, use_compiler

root = Path(".cache/round139").resolve()
torch.manual_seed(143)
rows = []
with (
    use_compiler(),
    metalport.enable("mps", root=root, placement=sys.argv[1]) as state,
    torch.inference_mode(),
):
    for name in (
        "_swiglu_backward_kernel",
        "_swiglu_backward_kernel_tiled",
        "_geglu_tanh_backward_kernel",
    ):
        gelu = "geglu" in name
        op = compile_triton(
            root
            / "Liger-Kernel/src/liger_kernel/ops"
            / ("geglu.py" if gelu else "swiglu.py"),
            name,
            command=sys.argv[2:] or [sys.executable, ".cache/round134/worker.py"],
        )
        for n, c, gain in ((3, 47, 1.25), (7, 97, 0.75)):
            with torch.inference_mode(False), torch.enable_grad():
                a, b, dy = torch.randn(3, n, c + 6)
                a.requires_grad_()
                b.requires_grad_()
                f = torch.nn.functional
                ref = (f.gelu(a, approximate="tanh") if gelu else f.silu(a * gain)) * b
                da, db = torch.autograd.grad(ref, (a, b), dy)
            u, x, y = [v.detach().to("mps") for v in (dy, a, b)]
            tiled = "tiled" in name
            block = 32 if tiled else 128
            grid = (n, (c + block - 1) // block) if tiled else (n,)
            args = (u, x, y, c + 6) + (() if gelu else (gain,))
            op[grid](*args, c, block)
            errors = []
            for out, orig, grad in ((x, a, da), (y, b, db)):
                torch.testing.assert_close(
                    out.cpu()[:, :c], grad[:, :c], atol=2e-5, rtol=2e-5
                )
                assert torch.equal(out.cpu()[:, c:], orig.detach()[:, c:])
                errors.append((out.cpu()[:, :c] - grad[:, :c]).abs().max().item())
            rows.append(dict(kernel=name, shape=[n, c], errors=errors))
    print(json.dumps(dict(rows=rows, counts=dict(state.counts))))
