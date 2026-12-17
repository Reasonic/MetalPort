"""Paired CUDA sources with status returns and caller-provided buffers."""

from pathlib import Path
import os
import sys
import json
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.extension_ops import load
from metalport.runtime import Unsupported
from metalport.benchmark import runtime_info

ROOT = Path(".cache/round135")


@torch.inference_mode(False)
@torch.enable_grad()
def case(mod, d, n, m):
    a, b = [torch.randn(2, k, d, requires_grad=True) for k in (n, m)]
    distances = (a[:, :, None] - b[:, None]).square().sum(-1)
    x, ix = distances.min(2)
    y, iy = distances.min(1)
    gx, gy = torch.randn_like(x), torch.randn_like(y)
    da, db = torch.autograd.grad((x, y), (a, b), (gx, gy))
    errors = []
    with torch.inference_mode():
        inputs = [t.detach().to("mps") for t in (a, b)]
        expected = [x, y, ix.int(), iy.int(), da, db]
        values = [torch.zeros_like(t, device="mps") for t in expected]
        assert mod.forward(*inputs, *values[:4]) == 1
        assert (
            mod.backward(*inputs, *values[4:], gx.to("mps"), gy.to("mps"), *values[2:4])
            == 1
        )
        for got, want in zip(values, expected, strict=True):
            torch.testing.assert_close(got.cpu(), want, rtol=2e-5, atol=2e-5)
            errors.append(float((got.cpu() - want).abs().max()))
    return dict(d=d, n=n, m=m, max_abs=errors)


def main():
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Disable fallback")
    torch.manual_seed(135)
    rows = []
    rejected = []
    with use_compiler(), metalport.enable("mps") as state:
        for d in (3, 2, 5, 6):
            folder = ROOT / f"chamfer{d}D"
            mod = load(
                "distance", [folder / "chamfer_cuda.cpp", folder / f"chamfer{d}D.cu"]
            )
            for n, m in [(32, 24), (72, 160), (520, 56)]:
                r = case(mod, d, n, m)
                print(r, flush=True)
                rows.append(r)
            # Original kernels split a four-way loop using a dimension-specific
            # bit mask. Some tails attempt to read uninitialized shared memory.
            for n in (33, 34, 35, 37, 39):
                if (d, n) not in {
                    (2, 33),
                    (2, 35),
                    (2, 37),
                    (2, 39),
                    (5, 34),
                    (5, 35),
                    (6, 33),
                    (6, 35),
                }:
                    rows.append(case(mod, d, n, 40))
                    continue
                x, y = [torch.randn(2, size, d, device="mps") for size in (n, 40)]
                outputs = [
                    torch.full((2, size), -8, device="mps", dtype=t)
                    for t in (torch.float32, torch.int32)
                    for size in (n, 40)
                ]
                try:
                    mod.forward(x, y, *outputs)
                except Unsupported as exc:
                    assert "shared-memory hazard" in str(exc)
                    assert all(torch.all(t == -8) for t in outputs)
                    rejected.append(
                        dict(d=d, n=n, m=40, reason=str(exc), preserved=True)
                    )
                else:
                    raise AssertionError("Uninitialized shared read was accepted")
        report = dict(
            rows=rows,
            rejected=rejected,
            runtime=runtime_info(torch),
            calls=dict(state.counts),
        )
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
