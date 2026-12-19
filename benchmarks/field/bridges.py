"""Exercise CUDA math, differentiable scores and mutable graph replay on MPS."""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

import metalport
from metalport import cupy_ops as cp
from metalport.compiler import cuda, use_compiler
from metalport.compiler.attention import compile_attention
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session

# Each case names an independently compilable API. Probe the same operation
# both directly and through the compatibility entry point.
MATH = (
    "asin acos sinh cosh asinh acosh atanh expm1 rsqrt rint fmod "
    "sinpif cospif sincosf __sincosf __tanf __powf __fdividef __frcp_rn __fsqrt_rn"
).split()
SCORES = "asin acos acosh atanh sinh cosh tan logit neg frac deg2rad rad2deg".split()
WRITES = (
    "sub_ div_ addcmul_ addcdiv_ lerp_ clamp_ clamp_min_ clamp_max_ "
    "relu_ sigmoid_ tanh_ sqrt_ rsqrt_ abs_ neg_ pow_ exp_ log_"
).split()
CASES = {
    **{"cuda/" + k: k for k in MATH},
    **{"score/" + k: k for k in SCORES},
    **{"state/" + k: k for k in WRITES},
}


def close(actual, expected, tolerance):
    value = actual.detach().cpu().double()
    truth = expected.detach().cpu().double()
    assert torch.isfinite(truth).all() and torch.isfinite(value).all()
    torch.testing.assert_close(
        value, truth, atol=tolerance, rtol=tolerance, equal_nan=False
    )
    return float((value - truth).abs().max())


@torch.inference_mode()
def device_math(name, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(259, generator=g) * 1.75 - 0.875
    x[:5] = torch.tensor([0.0, -0.5, 0.5, 0.25, -0.25])
    if name in {"acosh", "rsqrt", "__powf", "__frcp_rn", "__fsqrt_rn"}:
        x = x + 2
    if name in {"fmod", "rint", "sinpif", "cospif"}:
        x = x * 7
    arg = {"fmod": "a, 1.25f", "__powf": "a, 1.25f", "__fdividef": "a, 1.25f"}.get(
        name, "a"
    )
    stmt = f"y[i]={name}({arg});"
    if name in ("sincosf", "__sincosf"):
        stmt = f"float s,c; {name}(a,&s,&c); y[i]=s+0.5f*c;"
    source = f"""
    #include <math.h>
    extern "C" __global__ void probe(const float *x, float *y, int n) {{
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i<n) {{ float a=x[i]; {stmt} }}
    }}
    """

    def fc(a):
        return a.sin() + 0.5 * a.cos()

    oracle = {
        "rint": torch.round,
        "fmod": lambda a: torch.fmod(a, 1.25),
        "sinpif": lambda a: (a * torch.pi).sin(),
        "cospif": lambda a: (a * torch.pi).cos(),
        "sincosf": fc,
        "__sincosf": fc,
        "__tanf": torch.tan,
        "__powf": lambda a: a.pow(1.25),
        "__fdividef": lambda a: a / 1.25,
        "__frcp_rn": torch.reciprocal,
        "__fsqrt_rn": torch.sqrt,
    }
    ref = (oracle[name] if name in oracle else getattr(torch, name))(x.double())
    kernel = cuda(source, "probe")
    src = x.to("mps")
    out = torch.full_like(src, float("nan"))
    kernel.launch((3,), (128,), (src, out, len(x)), full=True)
    err = close(out, ref, 4e-6)
    with use_compiler(), metalport.enable("mps") as state:
        a = cp.asarray(x.numpy())
        b = cp.zeros_like(a)
        cp.RawModule(code=source).get_function("probe")(
            (5,), (64,), (a, b, np.int32(len(x)))
        )
        host = b.get()
        assert state.counts["compiler/llvm_metal"] >= 1
    other = close(torch.from_numpy(host), ref, 4e-6)
    assert torch.equal(out.cpu(), torch.from_numpy(host))
    return dict(max_abs=max(err, other), values=len(x), launches=2)


def score_test(name, seed):
    # Keep every domain-restricted transform inside its smooth interior.
    bias = {"acosh": 1.5, "logit": 0.5, "frac": 0.375}.get(name, 0.0)
    mult = 0.003 if name == "rad2deg" else 0.125

    def score(s, b, h, i, j):
        return getattr(torch, name)(s * mult + bias)

    def method(s, b, h, i, j):
        return getattr(s * mult + bias, name)()

    g = torch.Generator().manual_seed(seed)
    raw = [
        torch.rand(size, generator=g) - 0.5
        for size in ((2, 4, 5, 8), (2, 2, 11, 8), (2, 2, 11, 8))
    ]
    vec = [torch.randn(t.shape, generator=g) * 0.25 for t in raw]

    def run(device, modifier):
        dtype = torch.double if device == "cpu" else torch.float32
        q, k, v = xs = [t.to(device, dtype).requires_grad_() for t in raw]
        if device == "cpu":
            dot = q @ k.repeat_interleave(2, 1).transpose(-2, -1) * 0.25
            out = score(dot, None, None, None, None).softmax(-1) @ v.repeat_interleave(
                2, 1
            )
        else:
            out = compile_attention(modifier)(q, k, v, scale=0.25)
        first = torch.autograd.grad(out.square().sum() * 0.25, xs, create_graph=True)
        second = torch.autograd.grad(first, xs, [a.to(device, dtype) for a in vec])
        return (out, *first, *second)

    ref = run("cpu", None)
    with (
        torch.autograd.grad_mode.set_multithreading_enabled(False),
        session("mps", _training=True) as counts,
    ):
        errors = [
            [close(u, v, 3e-5) for u, v in zip(run("mps", fn), ref, strict=True)]
            for fn in (score, method)
        ]
        assert counts["compiler/attention_double_backward"] == 2, counts
    return dict(max_abs=max(map(max, errors)), outputs=14, hessian_vectors=6)


class Update(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name

    def forward(self, bank, x, idx):
        dest = bank[1::2].transpose(0, 1)[: x.shape[0]]
        if self.name in ("sub_", "div_"):
            getattr(dest, self.name)(x)
        elif self.name in ("addcmul_", "addcdiv_"):
            getattr(dest, self.name)(x, x + 0.25, value=0.5)
        elif self.name == "lerp_":
            dest.lerp_(x, x * 0.25)
        elif self.name == "clamp_":
            dest.clamp_(0.375, 1.25)
        elif self.name in ("clamp_min_", "clamp_max_", "pow_"):
            getattr(dest, self.name)(0.875)
        else:
            getattr(dest, self.name)()
        return bank.index_select(0, idx), dest


@torch.inference_mode()
def state_test(name, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    initial = torch.rand(10, 9, generator=g) * 2 + 0.125
    if name in ("abs_", "relu_", "neg_", "tanh_", "sigmoid_"):
        initial -= 1.0
    initial = initial.to(dtype)
    good = torch.tensor([1, 7], device="mps")
    bad = good + 10
    net = Update(name).eval()
    x = (torch.rand(7, 5, generator=g) + 0.25).to("mps", dtype)
    width = torch.export.Dim("width", min=1, max=7)
    with session("mps") as counts:
        for mode in ("journal", "staged"):
            bank = initial.to("mps")
            graph = capture_dynamic(
                net,
                (bank, x[:3], good),
                ({}, {0: width}, {}),
                mutable_inputs=(0,),
                state_mode=mode,
            )
            for n in (1, 7, 4):
                bank.copy_(initial)
                expected = bank.clone()
                try:
                    graph.replay(bank, x[:n], bad)
                except Unsupported as err:
                    assert "index" in str(err).lower(), str(err)
                else:
                    raise AssertionError("bad read accepted")
                assert torch.equal(bank, expected)
                ref = net(expected, x[:n], good)
                out = graph.replay(bank, x[:n], good)
                assert torch.equal(bank, expected)
                bank.zero_()
                assert all(torch.equal(a, b) for a, b in zip(ref, out, strict=True))
        assert counts["graph/journal_restore"] >= 3
    return dict(valid=6, rollback=6)


def run(case, seed):
    kind, key = case.split("/")
    return {"cuda": device_math, "score": score_test, "state": state_test}[kind](
        key, seed
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=491823)
    parser.add_argument("--only", choices=CASES)
    parser.add_argument(
        "--survey",
        action="store_true",
        help="Record rejected capabilities on the baseline",
    )
    args = parser.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
    ):
        raise RuntimeError("Requires MPS, assertions and disabled implicit fallback")
    report = dict(torch=torch.__version__, seed=args.seed, results={})
    for case in [args.only] if args.only else CASES:
        try:
            info = run(case, args.seed)
        except Unsupported as exc:
            if not args.survey:
                raise
            info = dict(
                rejected=re.sub(r" at 0x[0-9a-fA-F]+", "", str(exc).splitlines()[0])[
                    :150
                ]
            )
        report["results"][case] = info
        print(case, info, flush=True)
    with args.out.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
