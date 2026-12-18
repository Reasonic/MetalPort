"""Document input restrictions in the unchanged extension wrappers."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

import metalport
from benchmarks.frontier.boundaries import binding
from benchmarks.frontier.fetch import CUDA, kernels
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from metalport.runtime import Unsupported


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    items = list(kernels())
    torch.manual_seed(917501)
    info = runtime_info(torch)
    rows = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for i, values, reason in [
            (29, [torch.randn(7, 23), torch.randn(23, 1)], "float4 tail"),
            (
                59,
                [torch.randn(2, 2, 7, 9), 3, 2, 1, 1],
                "odd spatial dimensions with stride two",
            ),
        ]:
            op = binding(items[i])
            data = [x.to("mps") if torch.is_tensor(x) else x for x in values]
            try:
                op(*data)
            except Unsupported as exc:
                assert "overlapping writes" in str(exc) or "out of bounds" in str(exc)
                rows.append(dict(id=i, profile=reason, rejected=True, reason=str(exc)))
            else:
                raise AssertionError("Invalid profile accepted")
            for new, original in zip(data, values, strict=True):
                if torch.is_tensor(new):
                    assert torch.equal(new.cpu(), original)

        def difference(i, values, src, ref):
            op = binding(items[i])
            before = state.counts["compiler/llvm_metal"]
            y = op(*(v.to("mps") if torch.is_tensor(v) else v for v in values))
            assert state.counts["compiler/llvm_metal"] > before and y.is_mps
            actual = y.cpu()
            torch.testing.assert_close(actual, src, rtol=3e-5, atol=3e-5)
            assert not torch.allclose(actual, ref, rtol=3e-5, atol=3e-5)
            rows.append(
                dict(
                    id=i,
                    source_max_abs=float((actual - src).abs().max()),
                    operator_max_abs=float((actual - ref).abs().max()),
                )
            )

        x = torch.randn(2, 4, 5, 7)
        g, b = torch.randn(2, 4)
        stats = x.view(4, -1)
        src = F.batch_norm(x, stats.mean(1), stats.var(1, unbiased=False), g, b)
        difference(42, [x, g, b], src, F.batch_norm(x, None, None, g, b, training=True))
        signal = torch.ones(2, 2, 11)
        weight = torch.ones(2, 3, 3)
        ref = F.conv_transpose1d(signal, weight, stride=2, padding=1, output_padding=1)
        src = ref.clone()
        src[:, :, -1] = 0.0
        difference(80, [signal, weight, 2, 1, 1, 1], src, ref)
    assert info == runtime_info(torch)
    args.output.write_text(
        json.dumps(
            dict(software=info, manifest=CUDA, implicit_fallback=False, rows=rows),
            indent=2,
        )
        + "\n"
    )
    print(rows)


if __name__ == "__main__":
    main()
