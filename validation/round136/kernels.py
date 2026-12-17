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

ROOT = Path(".cache/round136").resolve()


def error(y, r):
    assert y.is_mps
    torch.testing.assert_close(y.cpu(), r, atol=2e-5, rtol=2e-5)
    return (y.cpu() - r).abs().max().item()


def sepconv():
    with use_compiler(), metalport.enable("mps", root=ROOT) as state:
        m = ModuleType("sepconv_cuda")
        p = ROOT / "sepconv_cuda.py"
        m.__file__ = str(p)
        LocalSource(m.__name__, p, state).exec_module(m)
        rows = []
        for b, c, h, w, k in [(1, 3, 13, 21, 3), (2, 2, 9, 17, 5), (1, 3, 13, 21, 3)]:
            x = torch.randn(b, c, h + k - 1, w + k - 1)
            v, u = [torch.randn(b, k, h, w) for _ in range(2)]
            patches = x.double().unfold(2, k, 1).unfold(3, k, 1)
            ref = torch.einsum(
                "bchwij,bihw,bjhw->bchw", patches, v.double(), u.double()
            )
            out = m.sepconv_func.apply(x.to("mps"), v.to("mps"), u.to("mps"))
            rows.append(error(out, ref.float()))
        assert state.counts["cupy/resident_mixed"] == 3
        return dict(errors=rows, calls=dict(state.counts))


def activation():
    op = compile_triton(
        ROOT / "ops.py",
        "sigmoid_fwd_kernel",
        command=sys.argv[2:],
        tuning_globals=dict(IS_INTEL=False, IS_AMD=False, autotune_cache_kwargs={}),
    )
    errors = []
    for rows in (3, 19, 19):
        x = torch.randn(rows, 33)
        X = x.to("mps")
        y = torch.zeros_like(X)
        op[lambda meta: ((x.numel() + meta["B"] - 1) // meta["B"],)](
            X, y, 33, 33, x.numel(), D=33
        )
        errors.append(error(y, x.sigmoid()))
    assert len(op.cache) == 2 and all(len(v) == 4 for v in op.timings.values())
    return dict(
        errors=errors,
        configs=op.configs,
        candidates=[len(v) for v in op.timings.values()],
    )


def kernel(name):
    if name == "fla":
        return activation()
    function = {
        "geglu": "_exact_forward_kernel",
        "swiglu": "_fg_kernel",
        "fused_add_rms_layernorm": "_add_rms_layernorm_inference",
    }[name]
    op = compile_triton(ROOT / (name + ".py"), function, command=sys.argv[2:])
    rows = []
    for width, long in [(117, True), (128, False), (17, True)]:
        x, r = [torch.randn(4, width) for _ in range(2)]
        X, R = x.to("mps"), r.to("mps")
        if name == "fused_add_rms_layernorm":
            w = torch.randn(width)
            op[(4,)](
                X,
                R,
                w.to("mps"),
                width,
                width,
                n_cols=width,
                eps=1e-5,
                HAS_RESIDUAL=long,
                BLOCK_SIZE=128,
            )
            z = x + r if long else x
            rows.append(
                [
                    error(X, torch.nn.functional.rms_norm(z, (width,), w, eps=1e-5)),
                    error(R, z),
                ]
            )
        else:
            out = torch.zeros_like(X)
            op[((x.numel() + 127) // 128,)](
                X, R, out, x.numel(), BLOCK_SIZE=128, LONG_INDEXING=long
            )
            fn = (
                torch.nn.functional.gelu
                if name == "geglu"
                else torch.nn.functional.silu
            )
            rows.append(error(out, fn(x) * r))
    return dict(errors=rows)


if __name__ == "__main__":
    from validation.round136.fetch import inputs

    inputs()
    rows = {}
    with torch.inference_mode():
        for name in ["sepconv", "geglu", "swiglu", "fused_add_rms_layernorm", "fla"]:
            torch.manual_seed(136)
            try:
                rows[name] = sepconv() if name == "sepconv" else kernel(name)
            except Exception as exc:
                traceback.print_exc(limit=-5)
                rows[name] = dict(error=str(exc)[:250])
            print(name, rows[name])
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
    if any("error" in row for row in rows.values()):
        sys.exit(1)
