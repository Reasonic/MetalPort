"""RAFT alternate correlation extension against bilinear sampling and CPU gradients."""

import sys
import json
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.runtime import Unsupported

ROOT = Path(".cache/round137/RAFT/alt_cuda_corr").resolve()


def sample(b, h, w, c, n, r):
    x = torch.randn(b, h, w, c, requires_grad=True)
    y = torch.randn(b, h + 1, w + 2, c, requires_grad=True)
    locations = torch.rand(b, n, h, w, 2) * torch.tensor([w + 2, h + 1]) - 0.5
    values = []
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            pos = locations + torch.tensor([dx, dy])
            grid = 2 * (pos + 0.5) / torch.tensor([w + 2, h + 1]) - 1
            f = torch.nn.functional.grid_sample(
                y.permute(0, 3, 1, 2), grid.reshape(b, n * h, w, 2), align_corners=False
            )
            values.append(
                (x[:, None] * f.permute(0, 2, 3, 1).reshape(b, n, h, w, c)).sum(-1)
            )
    expected = torch.stack(values, dim=2)
    grad = torch.randn_like(expected)
    gx, gy = torch.autograd.grad(expected, (x, y), grad)
    return (x.detach(), y.detach(), locations, grad), (
        expected.detach(),
        gx,
        gy,
        torch.zeros_like(locations),
    )


def run():
    rows = []
    with use_compiler(), metalport.enable("mps", root=ROOT) as state:
        import alt_cuda_corr as op

        for spec in [(1, 4, 8, 32, 1, 1), (1, 8, 8, 64, 2, 2), (2, 4, 16, 32, 1, 2)]:
            torch.manual_seed(137)
            with torch.inference_mode(False), torch.enable_grad():
                inputs, refs = sample(*spec)
            with torch.inference_mode():
                x, y, loc, grad = [v.to("mps") for v in inputs]
                r = spec[-1]
                (out,) = op.forward(x, y, loc, r)
                values = [out, *op.backward(x, y, loc, grad, r)]
                errors = []
                for v, z in zip(values, refs, strict=True):
                    assert v.is_mps
                    errors.append((v.cpu() - z).abs().max().item())
                    print(spec, errors[-1], flush=True)
                    torch.testing.assert_close(v.cpu(), z, rtol=2e-5, atol=1e-4)
                rows.append(dict(shape=spec, errors=errors))
        assert state.counts["compiler/llvm_metal"] == 6
        with torch.inference_mode():
            try:
                op.forward(x[:, :3].contiguous(), y, loc[:, :, :3].contiguous(), 1)
            except Unsupported as exc:
                assert "hazard" in str(exc), exc
            else:
                raise AssertionError("Expected uninitialized edge-tile read rejection")
    return dict(rows=rows, partial_tile="rejected")


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(run(), indent=2) + "\n")
