"""Run the original torch-ngp JIT extension from its Python encoder."""

import torch
import json
import sys
import metalport
from pathlib import Path
from metalport.compiler import use_compiler

root = Path(".cache/round139/torch-ngp").resolve()
sys.path.insert(0, str(root))
torch.manual_seed(143)
with (
    use_compiler(),
    metalport.enable("mps", root=root, placement=sys.argv[1]) as state,
    torch.inference_mode(),
):
    from freqencoder import freq

    rows = []
    for n, d, k in ((13, 2, 3), (129, 3, 6), (1029, 5, 8)):
        with torch.inference_mode(False), torch.enable_grad():
            x = torch.rand(n, d, requires_grad=True)
            ref = torch.cat(
                [x] + [f(x * (2**i)) for i in range(k) for f in (torch.sin, torch.cos)],
                1,
            )
            dy = torch.randn_like(ref)
            dx = torch.autograd.grad(ref, x, dy)[0]
        y = freq.FreqEncoder(d, k)(x.detach().to("mps"))
        result = torch.zeros_like(x, device="mps")
        freq._backend.freq_encode_backward(
            dy.to("mps"), y, n, d, k, ref.shape[1], result
        )
        errors = []
        for a, b, tol in ((y, ref, 1e-5), (result, dx, 0.003)):
            assert a.is_mps
            torch.testing.assert_close(a.cpu(), b.detach(), atol=tol, rtol=1e-5)
            errors.append((a.cpu() - b.detach()).abs().max().item())
        rows.append(dict(shape=[n, d, k], errors=errors))
    assert state.counts["compiler/llvm_metal"] == 6
    print(json.dumps(dict(rows=rows, counts=dict(state.counts))))
