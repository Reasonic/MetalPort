"""Shared device math from CUDA, CuPy, PyTorch extensions and Triton."""

from importlib.util import find_spec
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import metalport
from metalport.compat import transform
from metalport.compiler import cuda, use_compiler
from metalport.compiler.extension import resolve
from metalport.compiler.frontend import _source
from metalport import cupy_ops as cp
from metalport.runtime import Unsupported

CUDA = """
#include <math.h>
extern "C" __global__ void bucket(const float *x, float *out, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        float a=x[i];
        out[i]=EXPR;
    }
}
"""
SWITCH = """
#ifndef BUCKET_MODE
#define BUCKET_MODE 0
#endif
#if BUCKET_MODE == 1
#define APPLY(v) ceilf(v)
#elif BUCKET_MODE == 2
#define APPLY(v) truncf(v)
#else
#define APPLY(v) roundf(v)
#endif
""" + CUDA.replace("EXPR", "APPLY(a)")
HOST = """
torch::Tensor buckets(torch::Tensor x){
    auto y=torch::empty_like(x);
    int n=x.numel();
    bucket<<<(n+127)/128,128>>>(x.data_ptr<float>(),y.data_ptr<float>(),n);
    return y;
}
"""
TRITON = """import triton
import triton.language as tl

@triton.jit
def quantile(X, Y, n, B: tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    valid=i<n
    x=tl.load(X+i,mask=valid)
    t=tl.math.floor(x)+tl.math.ceil(x)
    tl.store(Y+i,t+tl.math.exp2(x),mask=valid)
"""
GPU = torch.backends.mps.is_available()
COMPILER = GPU and shutil.which("clang++") and find_spec("llvmlite")


def values():
    return torch.arange(-65, 66, dtype=torch.float32, device="mps") / 8


def rounded(x):
    return x.sign() * torch.floor(x.abs() + 0.5)


class DeviceMath(unittest.TestCase):
    def test_option_limits(self):
        for directive in (
            '#if __has_include("file")',
            "#if OTHER + 2",
            "#ifdef A extra",
            "#else + 1",
            '#endif #include "bad"',
            "#if BAD\\\n#ifdef X",
            "#pragma once",
        ):
            with self.subTest(directive=directive), self.assertRaises(Unsupported):
                _source(directive)

    @unittest.skipUnless(COMPILER, "MPS and Clang")
    @torch.inference_mode()
    def test_cuda(self):
        x = values()
        for name, ref in [
            ("ceilf", torch.ceil),
            ("roundf", rounded),
            ("truncf", torch.trunc),
            ("exp2f", torch.exp2),
            ("log2f", torch.log2),
        ]:
            with self.subTest(name=name):
                src = x.abs() + 1 if name == "log2f" else x
                y = torch.empty_like(src)
                cuda(CUDA.replace("EXPR", name + "(a)"), "bucket").launch(
                    (2,), (128,), (src, y, len(src)), full=True
                )
                torch.testing.assert_close(
                    y.cpu(), ref(src.cpu()), rtol=1e-6, atol=1e-6
                )

    @unittest.skipUnless(COMPILER, "MPS and Clang")
    def test_cupy(self):
        with use_compiler(), metalport.enable("mps"):
            x = values().cpu()
            a = cp.asarray(x.numpy())
            for mode, ref in enumerate((rounded, torch.ceil, torch.trunc)):
                module = cp.RawModule(code=SWITCH, options=(f"-DBUCKET_MODE={mode}",))
                y = cp.zeros_like(a)
                module.get_function("bucket")((2,), (128,), (a, y, np.int32(len(x))))
                np.testing.assert_array_equal(y.get(), ref(x).numpy())

    @unittest.skipUnless(COMPILER, "MPS and Clang")
    def test_extension(self):
        with use_compiler(), metalport.enable("mps"):
            x = values()
            for mode, ref in [(None, rounded), (1, torch.ceil), (2, torch.trunc)]:
                flags = [] if mode is None else [f"-DBUCKET_MODE={mode}"]
                op = resolve(
                    "", SWITCH + HOST, ["buckets"], {"extra_cuda_cflags": flags}
                )
                self.assertTrue(torch.equal(op.buckets(x), ref(x)))

    @unittest.skipUnless(GPU, "MPS")
    def test_triton(self):
        with TemporaryDirectory() as root, metalport.enable("mps") as state:
            p = Path(root) / "kernel.py"
            p.write_text(TRITON)
            env = {}
            exec(transform(p)[0], env)
            x = values()
            y = x.new_full((x.numel() + 2,), -100.0)
            env["quantile"][(2,)](x, y[1:-1], len(x), 128)
            a = x.cpu()
            torch.testing.assert_close(
                y[1:-1].cpu(), a.floor() + a.ceil() + a.exp2(), rtol=1e-6, atol=1e-6
            )
            self.assertEqual(y[0].item(), -100.0)
            self.assertEqual(y[-1].item(), -100.0)
            self.assertEqual(state.counts["triton.pointwise/metal"], 1)
