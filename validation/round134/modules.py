"""Run pinned upstream CuPy layers and Triton programs without editing source."""

import hashlib
import json
import sys
import traceback
import os
from pathlib import Path
from types import ModuleType
import torch
import metalport
from metalport.compat import LocalSource
from metalport.compiler import compile_triton, use_compiler
from metalport.benchmark import runtime_info

ROOT = Path(".cache/round134").resolve()
LOCK = json.loads(Path(__file__).with_name("modules.json").read_text())


def source(name):
    p = ROOT / (name + ".py")
    if hashlib.sha256(p.read_bytes()).hexdigest() != LOCK[name]["sha256"]:
        raise ValueError("unverified upstream code")
    return p


def layer(name):
    path = source(name)
    with use_compiler(), metalport.enable("mps", root=ROOT) as state:
        module = ModuleType(name)
        module.__file__ = str(path)
        LocalSource(name, path, state).exec_module(module)
        rows = []
        if name == "assa":
            for size in (3, 5):
                net = module.IDynamicDWConv(4, size, True).eval().to("mps")
                for b, h, w in [(1, 19, 25), (2, 12, 8)]:
                    host = torch.randn(b, 4, h, w, device="cpu")
                    x = host.to("mps")
                    y = net(x)
                    kernels = torch.nn.functional.conv2d(
                        host,
                        net.weight.weight.cpu(),
                        net.weight.bias.cpu(),
                        padding=1,
                        groups=4,
                    )
                    patches = torch.nn.functional.unfold(host, size, padding=size // 2)
                    expected = (
                        (patches * kernels.flatten(2))
                        .reshape(b, 4, size * size, h, w)
                        .sum(2)
                    )
                    torch.testing.assert_close(y.cpu(), expected, atol=2e-5, rtol=2e-5)
                    rows.append((y.cpu() - expected).abs().max().item())
            return dict(errors=rows, calls=dict(state.counts))
        for dim in (2, 3):
            for size in (3, 5):
                op = (
                    (
                        module.Shift(size, dim)
                        if name == "eccoshift"
                        else module.LIFSpike(size, dim=dim)
                    )
                    .eval()
                    .to("mps")
                )
                for shape in [(1, 15, 17, 29), (2, 10, 6, 8)]:
                    x = torch.randn(*shape, device="cpu")
                    y = op(x.to("mps"))
                    if name == "eccoshift":
                        r = module.torch_shift(x, size, dim)
                    else:
                        r = x.clone().transpose(dim, 3)
                        a = x.transpose(dim, 3)
                        for start in range(0, a.size(-1) - size + 1, size):
                            v = 0.0
                            for j in range(start, start + size):
                                u = v * 0.25 + a[..., j]
                                r[..., j] = u.clamp_min(0.25)
                                v = torch.where(u > 0.25, 0.0, u)
                        r = r.transpose(dim, 3)
                    torch.testing.assert_close(y.cpu(), r, atol=1.0e-6, rtol=1.0e-6)
                    rows.append((y.cpu() - r).abs().max().item())
        return dict(errors=rows, calls=dict(state.counts))


def triton(gated):
    name = "_fused_" + ("gate_" if gated else "") + "modulate_layernorm_kernel"
    op = compile_triton(source("dit"), name, command=sys.argv[2:])
    rows = []
    for width in (117, 128, 1031):
        n, t = 2, 3
        x, residual = [torch.randn(n, t, width) for _ in range(2)]
        gate, shift, scale = [torch.randn(n, 1, width) for _ in range(3)]
        ref = x * gate + residual if gated else x
        expected = torch.nn.functional.layer_norm(ref, (width,)) * (1 + scale) + shift
        out = torch.zeros_like(x)
        args = (
            [x, gate, residual, shift, scale, out, torch.zeros_like(x)]
            if gated
            else [x, shift, scale, out]
        )
        args = [a.to("mps") for a in args]
        op[(n * t,)](
            *args,
            width,
            t,
            1.0e-5,
            *([width, 1] * len(args)),
            BLOCK_SIZE=min(1024, 1 << (width - 1).bit_length()),
        )
        if gated:
            torch.testing.assert_close(args[-1].cpu(), ref, rtol=1.0e-6, atol=1.0e-6)
        y = args[-2 if gated else -1].cpu()
        torch.testing.assert_close(y, expected, rtol=2.0e-5, atol=2.0e-5)
        rows.append(dict(width=width, max_error=(y - expected).abs().max().item()))
    return rows


@torch.inference_mode()
def main():
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("disable fallback")
    results = {}
    for key in ["eccoshift", "dehaze", "assa", "layernorm", "gated"]:
        torch.manual_seed(134)
        try:
            results[key] = layer(key) if key in LOCK else triton(key == "gated")
        except Exception as exc:
            traceback.print_exc()
            results[key] = dict(error=type(exc).__name__, message=str(exc)[:175])
        print(key, results[key], flush=True)
    Path(sys.argv[1]).write_text(
        json.dumps(dict(runtime=runtime_info(torch), results=results), indent=2) + "\n"
    )
    if any("error" in v for v in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
