"""Regression checks for typed math, score derivatives and graph ownership."""

import shutil
import unittest
from importlib.util import find_spec

import torch
from torch.export import Dim

from benchmarks.field import bridges
from metalport.compiler import cuda
from metalport.compiler.attention import compile_attention
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported

MPS = torch.backends.mps.is_available()
CLANG = bool(shutil.which("clang") and find_spec("llvmlite"))


class Operations(unittest.TestCase):
    @unittest.skipUnless(CLANG, "requires Clang and llvmlite")
    def test_no_implicit_double_narrowing(self):
        for expr in ("acos(x[0])", "expm1(x[0])", "fmod(x[0],1.f)", "rint(x[0])"):
            with (
                self.subTest(expr=expr),
                self.assertRaisesRegex(Unsupported, "no matching"),
            ):
                cuda('extern "C" __global__ void f(double *x){x[0]=' + expr + ";}", "f")

    @unittest.skipUnless(CLANG and MPS, "requires Clang, llvmlite and MPS")
    def test_device_math(self):
        for key in bridges.MATH:
            with self.subTest(key=key):
                bridges.device_math(key, 907127)

    @unittest.skipUnless(MPS, "requires MPS")
    def test_derivatives(self):
        for key in bridges.SCORES:
            with self.subTest(key=key):
                bridges.score_test(key, 907127)

    @unittest.skipUnless(MPS, "requires MPS")
    @torch.inference_mode()
    def test_dynamic_fusion(self):
        class Net(torch.nn.Module):
            def forward(self, q, k, v):
                s = q @ k.transpose(-2, -1)
                t = torch.atanh(s.tanh() * 0.5)
                return torch.softmax(t.sinh().deg2rad(), -1) @ v

        net = Net().eval()

        def sample(n):
            return tuple(
                torch.randn(1, 2, t, 16, device="mps") * 0.25 for t in (n, 23, 23)
            )

        graph = capture_dynamic(
            net, sample(5), ({2: Dim("n", min=2, max=9)}, {}, {}), fuse_attention=True
        )
        self.assertEqual(graph.fusions, 1)
        for n in (2, 9):
            args = sample(n)
            torch.testing.assert_close(
                graph.replay(*args), net(*args), atol=3e-5, rtol=3e-5
            )

    def test_no_silent_logit_clipping(self):
        def score(s, b, h, i, j):
            return torch.logit(s, eps=0.01)

        with self.assertRaises(Unsupported):
            compile_attention(score)

    @unittest.skipUnless(MPS, "requires MPS")
    def test_rollback(self):
        for key in bridges.WRITES:
            with self.subTest(key=key):
                for dtype in (torch.float32, torch.float16, torch.bfloat16):
                    with self.subTest(dtype=dtype):
                        bridges.state_test(key, 907127, dtype)

    @unittest.skipUnless(MPS, "requires MPS")
    @torch.inference_mode()
    def test_writes_need_ownership_and_floating_point(self):
        class Abs(torch.nn.Module):
            def forward(self, x):
                return x.abs_()

        for dtype, mutable in ((torch.float32, ()), (torch.int32, (0,))):
            x = torch.full((4, 5), -1, device="mps", dtype=dtype)
            with self.subTest(dtype=dtype), self.assertRaises(Unsupported):
                capture_dynamic(
                    Abs().eval(),
                    (x,),
                    ({0: Dim("n", min=2, max=9)},),
                    mutable_inputs=mutable,
                )
            self.assertTrue(torch.equal(x, torch.full_like(x, -1)))
