"""Original upstream CuPy forward and Triton JIT functions against CPU oracles."""

import json
import sys
import traceback
from types import ModuleType
from pathlib import Path
import torch
import metalport
from metalport.compat import LocalSource
from metalport.compiler import compile_triton, use_compiler

ROOT = Path(".cache/round137").resolve()


def error(y, r):
    assert y.is_mps
    torch.testing.assert_close(y.cpu(), r, atol=2e-5, rtol=2e-5)
    return (y.cpu() - r).abs().max().item()


def triton_test(name):
    op = compile_triton(
        ROOT / "ops.py",
        name,
        command=sys.argv[2:],
        tuning_globals=dict(IS_INTEL=False, IS_AMD=False, autotune_cache_kwargs={}),
    )
    results = []
    for rows in (3, 19, 19):
        x = torch.randn(rows, 49)
        dy = torch.randn(rows, 42)
        valid = x[:, :33]
        y = torch.zeros(rows, 33, device="mps")

        def grid(meta):
            return ((y.numel() + meta["B"] - 1) // meta["B"],)

        if "bwd" in name:
            op[grid](x.to("mps"), dy.to("mps"), y, 49, 42, 33, y.numel(), D=33)
            f = valid.sigmoid()
            expected = dy[:, :33] * (
                f * (1 - f) if "sigmoid" in name else valid.clamp_max(0).exp()
            )
        else:
            op[grid](x.to("mps"), y, 49, 33, y.numel(), D=33)
            expected = torch.where(valid >= 0, valid + 1, valid.exp())
        results.append(error(y, expected))
    return dict(errors=results, candidates=[len(v) for v in op.timings.values()])


def cupy_test(name):
    with use_compiler(), metalport.enable("mps", root=ROOT) as state:
        m = ModuleType(name)
        p = (
            ROOT
            / "softmax-splatting"
            / (
                "softsplat_cuda.py"
                if name == "splat"
                else "correlation/correlation_cuda.py"
            )
        )
        m.__file__ = str(p)
        LocalSource(name, p, state).exec_module(m)
        results = []
        for b, c, h, w in [(1, 8, 7, 11), (2, 32, 6, 9), (1, 8, 7, 11)]:
            x = torch.randn(b, c, h, w)
            if name == "splat":
                flow = torch.randn(b, 2, h, w)
                expected = torch.zeros_like(x)
                for batch in range(b):
                    for i in range(h):
                        for j in range(w):
                            a, d = (
                                flow[batch, :, i, j] + torch.tensor([j, i])
                            ).tolist()
                            import math

                            for u in (math.floor(a), math.floor(a) + 1):
                                for v in (math.floor(d), math.floor(d) + 1):
                                    if 0 <= u < w and 0 <= v < h:
                                        expected[batch, :, v, u] += (
                                            x[batch, :, i, j]
                                            * (1 - abs(a - u))
                                            * (1 - abs(d - v))
                                        )
                y = m.softsplat(x.to("mps"), flow.to("mps"), None, "sum")
            else:
                z = torch.randn_like(x)
                patches = torch.nn.functional.unfold(z, 9, padding=4).view(
                    b, c, 81, h, w
                )
                expected = (x[:, :, None] * patches).mean(1)
                y = m.FunctionCorrelation(x.to("mps"), z.to("mps"))
            results.append(error(y, expected))
        assert state.counts["compiler/llvm_metal"] >= 3
        return dict(errors=results, calls=dict(state.counts))


if __name__ == "__main__":
    rows = {}
    with torch.inference_mode():
        for name in [
            "splat",
            "correlation",
            "elu_p1_fwd_kernel",
            "elu_p1_bwd_kernel",
            "sigmoid_bwd_kernel",
        ]:
            torch.manual_seed(137)
            try:
                rows[name] = (
                    triton_test(name) if name.endswith("kernel") else cupy_test(name)
                )
            except Exception as exc:
                traceback.print_exc(limit=6)
                rows[name] = dict(error=str(exc)[:550])
            print(name, rows[name], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
    if any("error" in r for r in rows.values()):
        sys.exit(1)
