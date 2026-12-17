"""Unchanged TorchSparse backend imports, grouped reductions and interpolation."""

from importlib import import_module
from pathlib import Path
import torch
import json
import sys
import time
import metalport
from metalport.compiler import use_compiler

root = Path(".cache/round139/torchsparse").resolve()
sys.path.insert(0, str(root))
torch.manual_seed(141)


def check(a, b):
    assert a.is_mps
    torch.testing.assert_close(a.cpu(), b.detach(), atol=2e-5, rtol=2e-5)
    return (a.cpu() - b.detach()).abs().max().item()


with (
    use_compiler(),
    metalport.enable("mps", root=root, placement=sys.argv[1]) as state,
    torch.inference_mode(),
):
    count, vox, devox = [
        import_module("torchsparse.nn.functional." + name)
        for name in ("count", "voxelize", "devoxelize")
    ]
    m = import_module("torchsparse.backend")
    rows = []
    for n, c in ((17, 5), (257, 32), (1025, 64)):
        with torch.inference_mode(False), torch.enable_grad():
            idx = torch.randint(-1, 12, (n,), dtype=torch.int32)
            valid = idx >= 0
            counts = torch.bincount(idx[valid], minlength=13).int()
            x = torch.randn(n, c, requires_grad=True)
            ref = torch.zeros(13, c).index_add(0, idx[valid], x[valid]) / counts[
                :, None
            ].clamp_min(1)
            dy = torch.randn_like(ref)
            dx = torch.autograd.grad(ref, x, dy)[0]
            ind = torch.randint(-1, 13, (n, 8), dtype=torch.int32)
            weight = torch.rand(n, 8).softmax(-1)
            feat = torch.randn(13, c, requires_grad=True)
            interp = (feat[ind.clamp_min(0)] * (weight * (ind >= 0))[..., None]).sum(1)
            grad = torch.randn_like(interp)
            df = torch.autograd.grad(interp, feat, grad)[0]

        def gpu(t):
            return t.detach().to("mps")

        ids = gpu(idx)
        ct = count.spcount(ids, 13)
        errors = [check(ct, counts)]
        y = vox.spvoxelize(gpu(x), ids, ct)
        errors.append(check(y, ref))
        errors.append(check(m.voxelize_backward_cuda(gpu(dy), ids, ct, n), dx))
        f, ii, w = map(gpu, (feat, ind, weight))
        errors.append(check(devox.spdevoxelize(f, ii, w), interp))
        errors.append(check(m.devoxelize_backward_cuda(gpu(grad), ii, w, 13), df))
        torch.mps.synchronize()
        t = time.perf_counter()
        devox.spdevoxelize(y, ii, w)
        torch.mps.synchronize()
        rows.append(
            dict(shape=[n, c], errors=errors, ms=(time.perf_counter() - t) * 1000)
        )
    assert state.counts["compiler/llvm_metal"] == 18
    # Round 156 adds support for half atomic additions.
    hx = torch.arange(24, dtype=torch.float16).reshape(8, 3) / 8
    hi = torch.arange(8, dtype=torch.int32) % 4
    hc = torch.full((4,), 2, dtype=torch.int32)
    actual = m.voxelize_forward_cuda(gpu(hx), gpu(hi), gpu(hc))
    check(actual, (hx[:4] + hx[4:]) / 2)
    print(json.dumps(dict(rows=rows, counts=dict(state.counts))))
