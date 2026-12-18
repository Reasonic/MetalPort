"""Isolated before/after probes across multiple compatibility checklist items."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from metalport.benchmark import runtime_info
from metalport import cupy_ops as cp
from metalport.compiler import compile_attention, use_compiler
from metalport.graph import capture_with_backend
from metalport.runtime import session

REGRESSIONS = {
    "P09/ties": "test_tiles.BlockFP8.test_codes_and_ties",
    "U07/clamp": "test_attention_grad.AttentionGrad.test_piecewise_score_cancellation",
    "P09/rounding": "test_fp8_storage.Storage.test_mps",
    "U07/dense": "test_attention_routes.AttentionRoutes.test_unmasked_dense",
}
GRAPH = {
    "channel_sum": lambda x: x.sum((2, 3)),
    "log_softmax": lambda x: F.log_softmax(x, 1),
    "avg_pool": lambda x: F.avg_pool2d(x, 3, 2, 1),
    "flip": lambda x: x.flip((2, 3)),
    "pixel_shuffle": lambda x: F.pixel_shuffle(x, 2),
    "variance": lambda x: x.var(-1, correction=0),
    "norm": lambda x: torch.linalg.vector_norm(x, dim=1),
    "roll": lambda x: x.roll((1, -2), (2, 3)),
    "adaptive_pool": lambda x: F.adaptive_avg_pool2d(x, (2, 3)),
    "product": lambda x: x.prod(1),
    "logsumexp": lambda x: x.logsumexp(-1),
    "pixel_unshuffle": lambda x: F.pixel_unshuffle(x, 2),
    "nearest": lambda x: F.interpolate(x, scale_factor=2.0, mode="nearest"),
    "stdev": lambda x: x.std(1, correction=1, keepdim=True),
}
ARRAYS = {
    "stack": lambda m, x: m.stack((x, x + 1), axis=-1),
    "squeeze": lambda m, x: m.squeeze(x, axis=1),
    "swapaxes": lambda m, x: m.swapaxes(x, 0, -1),
    "moveaxis": lambda m, x: m.moveaxis(x, (0, 2), (2, 0)),
    "ravel": lambda m, x: m.ravel(x.T),
    "repeat": lambda m, x: m.repeat(x, 3, axis=-1),
    "tile": lambda m, x: m.tile(x, (2, 3)),
    "argmax": lambda m, x: m.argmax(x, axis=-1, keepdims=True),
    "argmin": lambda m, x: m.argmin(x),
    "cumsum": lambda m, x: m.cumsum(x, axis=-1),
    "matmul": lambda m, x: m.matmul(x, m.swapaxes(x, -1, -2)),
    "broadcast_to": lambda m, x: m.broadcast_to(x, (5, 3, 7)) + x,
}
SCORES = {
    "atan": lambda s, b, h, i, j: torch.atan(s),
    "asinh": lambda s, b, h, i, j: s.asinh(),
    "log10": lambda s, b, h, i, j: torch.log10(1 + s.square()),
    "reciprocal": lambda s, b, h, i, j: (1 + s.square()).reciprocal(),
    "expm1": lambda s, b, h, i, j: torch.expm1(0.25 * s),
    "leaky_relu": lambda s, b, h, i, j: F.leaky_relu(s, negative_slope=0.125),
    "elu": lambda s, b, h, i, j: F.elu(s, alpha=0.25),
    "softsign": lambda s, b, h, i, j: F.softsign(s),
}
CUDA = {
    "sinhf": torch.sinh,
    "coshf": torch.cosh,
    "asinhf": torch.asinh,
    "atanhf": torch.atanh,
    "acoshf": torch.acosh,
    "expm1f": torch.expm1,
}
PTX = {
    "lg2": torch.log2,
    "tanh": torch.tanh,
    "sin": torch.sin,
    "cos": torch.cos,
    "rsqrt": torch.rsqrt,
    "rcp": torch.reciprocal,
}


def regression(name):
    result = unittest.TestResult()
    unittest.defaultTestLoader.loadTestsFromName(REGRESSIONS[name]).run(result)
    if result.skipped or result.errors or result.testsRun != 1:
        raise RuntimeError("Missing or invalid regression test")
    if result.failures:
        raise AssertionError(REGRESSIONS[name])
    return 1


@torch.inference_mode()
def graph(key):
    fn = GRAPH[key]
    x = torch.randn(2, 4, 8, 12, device="mps")
    calls = []

    def program(x):
        calls.append(1)
        return fn(x)

    g, out = capture_with_backend("aten", program, x)
    for _ in range(3):
        x.normal_()
        g.replay()
        torch.testing.assert_close(out, fn(x), rtol=0, atol=0)
    assert calls == [1]
    return 3


@torch.inference_mode()
def array(key):
    x = np.random.default_rng(118).normal(size=(5, 1, 7)).astype(np.float32)
    fn = ARRAYS[key]
    with session("mps"), use_compiler():
        for data in (x, x[::-1].copy(), x * 0):
            y = fn(cp, cp.asarray(data))
            assert y.device.type == "mps"
            host = cp.asnumpy(y)
            ref = fn(np, data)
            assert host.shape == ref.shape and host.dtype == ref.dtype
            np.testing.assert_allclose(host, ref, rtol=2e-5, atol=2e-6)
    return 3


def score(key):
    fn = SCORES[key]
    compiled = compile_attention(fn)
    for heads, m, n, d in ((1, 3, 17, 16), (4, 9, 35, 31)):
        inputs = [
            torch.randn(1, h, size, d) * 0.5 for h, size in ((heads, m), (1, n), (1, n))
        ]
        q, k, v = [x.clone().requires_grad_() for x in inputs]
        s = (q @ k.transpose(-1, -2)) * d**-0.5
        expected = fn(s, None, None, None, None).softmax(-1) @ v
        args = [x.to("mps").requires_grad_() for x in inputs]
        actual = compiled(*args)
        grad = torch.randn_like(expected)
        actual.backward(grad.to("mps"))
        expected.backward(grad)
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)
        for a, b in zip(args, [q, k, v]):
            torch.testing.assert_close(a.grad.cpu(), b.grad, atol=3e-5, rtol=3e-5)
    return 2


def assembly(key):
    return f""".version 8.5
.target sm_89
.address_size 64
.visible .entry unary(.param .u64 src, .param .u64 dst)
{{
.reg .b32 %r<2>;
.reg .b64 %d<8>;
.reg .f32 %f<3>;
ld.param.u64 %d1, [src];
ld.param.u64 %d2, [dst];
mov.u32 %r1, %tid.x;
cvta.to.global.u64 %d3, %d1;
cvta.to.global.u64 %d4, %d2;
mul.wide.u32 %d5, %r1, 4;
add.s64 %d6, %d3, %d5;
add.s64 %d7, %d4, %d5;
ld.global.f32 %f1, [%d6];
{key}.approx.f32 %f2, %f1;
st.global.f32 [%d7], %f2;
ret;
}}
"""


@torch.inference_mode()
def kernel(key):
    with session("mps") as state, use_compiler(), tempfile.TemporaryDirectory() as tmp:
        if key in PTX:
            path = Path(tmp) / "unary.ptx"
            path.write_text(assembly(key))
            op = cp.RawModule(path=str(path)).get_function("unary")
            fn = PTX[key]
        else:
            op = cp.RawKernel(
                'extern "C" __global__ void unary(const float* x, float* y) { int i=threadIdx.x; y[i]='
                + key
                + "(x[i]); }",
                "unary",
            )
            fn = CUDA[key]
        for n in (3, 67, 129):
            x = torch.linspace(-0.9, 0.9, n)
            if key in ("lg2", "rsqrt", "rcp", "acoshf"):
                x = x.abs() + 1
            a = cp.asarray(x.to("mps"))
            y = cp.zeros_like(a)
            op((1,), (n,), (a, y))
            torch.testing.assert_close(
                torch.from_numpy(cp.asnumpy(y)), fn(x), atol=1e-6, rtol=3e-6
            )
        assert state["compiler/llvm_metal"] == 3
    return 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--items", nargs="+")
    parser.add_argument("--regressions", action="store_true")
    args = parser.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error("Enable assertions, MPS and disable CPU fallback")
    torch.set_num_threads(1)
    tasks = {}
    if args.regressions:
        tasks = {k: (regression, k) for k in REGRESSIONS}
    else:
        groups = [
            ("U11", GRAPH, graph),
            ("U04", ARRAYS, array),
            ("U07", SCORES, score),
            ("U01", CUDA, kernel),
            ("U17", PTX, kernel),
        ]
        for i in range(max(len(keys) for _, keys, _ in groups)):
            for item, keys, fn in groups:
                if i < len(keys):
                    key = list(keys)[i]
                    tasks[f"{item}/{key}"] = (fn, key)
    results = []
    for name, (fn, key) in tasks.items():
        if (
            args.items
            and name.split("/")[0] not in args.items
            and name not in args.items
        ):
            continue
        torch.manual_seed(928)
        try:
            count = fn(key)
            result = dict(name=name, passed=True, checks=count)
        except Exception as exc:
            message = str(exc).strip().replace(str(Path.cwd()), "<workspace>")
            result = dict(
                name=name,
                passed=False,
                error=type(exc).__name__,
                detail=message.splitlines()[0][:165] if message else "",
            )
        results.append(result)
        print(
            name, result.get("error", "OK"), result.get("detail", "")[:100], flush=True
        )
    args.dest.write_text(
        json.dumps(
            dict(
                software=runtime_info(torch), implicit_fallback=False, results=results
            ),
            indent=2,
        )
        + "\n"
    )
    if not all(r["passed"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
