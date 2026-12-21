"""Run libdevice range reduction from an unchanged upstream Triton source."""

import sys

import torch

import metalport
from metalport.compiler import use_compiler

from . import ROOT, save, source


@torch.inference_mode()
def main(output):
    source("sin_kernel.py")
    sys.path.insert(0, str(ROOT))
    cmd = (sys.executable, "-m", "benchmarks.field.offline_triton")
    torch.manual_seed(441)
    rows = []
    with use_compiler(triton_command=cmd), metalport.enable("mps", root=ROOT) as r:
        import sin_kernel

        assert len(sin_kernel.result_gold) == 4
        extremes = torch.tensor(
            [
                -0.0,
                0.0,
                -1.0,
                1.0,
                torch.finfo(torch.float32).max,
                -torch.finfo(torch.float32).max,
                float("inf"),
                -float("inf"),
                float("nan"),
                1e-30,
                -1e-30,
            ]
        )
        for label, x in (
            ("empty", torch.empty(0)),
            ("edges", extremes),
            ("normal", torch.linspace(-100, 100, 5001)),
            ("wide", torch.randn(4095) * 1e22),
            ("boundaries", torch.arange(-2048, 2049) * torch.pi / 2),
        ):
            got = sin_kernel.call_kernel(x.to("mps"))
            assert got.is_mps and got.dtype == torch.float32
            ref = x.double().sin()
            actual = got.cpu().double()
            torch.testing.assert_close(actual, ref, atol=2e-7, rtol=0, equal_nan=True)
            diff = (actual - ref).abs()[ref.isfinite()]
            rows.append(
                dict(
                    case=label,
                    n=x.numel(),
                    max_abs=float(diff.max()) if diff.numel() else 0,
                )
            )
        counts = dict(r.counts)
        assert (
            counts["compiler/triton_empty"] == 2 and counts["compiler/llvm_metal"] == 7
        )
    save(output, rows=rows, calls=counts)


if __name__ == "__main__":
    main(sys.argv[1])
