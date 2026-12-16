"""Numerical and fail-closed tests for portable inference operations."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from metalport import extension_ops, fp8
from metalport.compat import prepare, transform
from metalport.runtime import Unsupported, session
from metalport.vector import Tile


PROGRAM = """import triton
import triton.language as tl

@triton.jit
def f(src, dst, n, B: tl.constexpr):
    p = tl.program_id(0)
    col = p * B + tl.arange(0, B)
    mask = col < n
    x = tl.load(src + col, mask=mask, other=0)
    value = tl.sum(x * x, axis=0)
    tl.store(dst + p, value)
"""

NORMALIZE = PROGRAM.replace("other=0", "other=-float('inf')").split("    value =")[0] + """    a = tl.exp(x - tl.max(x, axis=0))
    tl.store(dst + col, a / tl.sum(a, axis=0), mask=mask)
"""


class Reductions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"ops.py"

    def compile(self, source):
        self.path.write_text(source)
        self.assertEqual(prepare(self.path)["review_count"], 0)
        scope = {}
        exec(transform(self.path)[0], scope)
        return scope["f"]

    def check(self, device):
        energy = self.compile(PROGRAM)
        normalize = self.compile(NORMALIZE)
        minimum = self.compile(PROGRAM.replace("tl.sum(x * x", "tl.min(x").replace("other=0", "other=float('inf')"))
        with session(device) as counts:
            for n in (1, 127, 128, 129, 1049):
                ref = torch.linspace(-3, 3, n)
                x = ref.to(device)
                blocks = (n+127)//128
                dest = x.new_full((blocks+2,), -11.)
                energy[(blocks,)](x, dest[1:-1], n, 128)
                expected = torch.stack([part.square().sum() for part in ref.split(128)])
                torch.testing.assert_close(dest[1:-1].cpu(), expected)
                minimum[(blocks,)](x, dest[1:-1], n, 128)
                torch.testing.assert_close(dest[1:-1].cpu(), ref[::128])
                self.assertTrue((dest[[0,-1]] == -11).all())
                value = torch.empty_like(x)
                normalize[(blocks,)](x, value, n, 128)
                expected = torch.cat([part.softmax(0) for part in ref.split(128)])
                torch.testing.assert_close(value.cpu(), expected)
            self.assertEqual(counts["triton.reduce/torch"], 15)

    def test_programs(self):
        self.check("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_mps_programs(self):
        self.check("mps")

    def test_unproven_shapes(self):
        for text in (PROGRAM.replace(", other=0", ""), PROGRAM.replace("axis=0", "axis=1"),
                     PROGRAM.replace("dst + p", "dst + p + 1"), PROGRAM.replace("p, value", "p, x"),
                     PROGRAM.replace("tl.sum", "tl.cumsum"), PROGRAM.replace("other=0", "other=9")):
            self.path.write_text(text)
            self.assertGreater(prepare(self.path)["review_count"], 0)
        fn = self.compile(PROGRAM)
        with session("cpu"):
            for dtype, size in ((torch.float32, 3), (torch.float16, 2)):
                out = torch.full((size,), 71., dtype=dtype)
                with self.assertRaises(Unsupported):
                    fn[(2,)](torch.ones(65, dtype=dtype), out, 65, 64)
                self.assertTrue((out == 71).all())

    def test_invalid_matrix_contracts(self):
        fn = Tile(("grouped_matmul", tuple(f"p{i}" for i in range(17))))
        x = torch.randn(17, 16, dtype=torch.float16)
        y = torch.randn(16, 3, dtype=torch.float16)
        out = x.new_zeros(17,3)
        args = [x,y,out,17,3,16,*x.stride(),*y.stride(),*out.stride(),16,16,16,4,""]
        with session("cpu"):
            for idx, val in [(6,17),(16,"leaky_relu"),(13,5),(3,18)]:
                bad = args.copy()
                bad[idx] = val
                with self.assertRaises(Unsupported):
                    fn[(2,)](*bad)
            with self.assertRaises(Unsupported):
                fn[(1,)](*args)
            self.assertTrue((out==0).all())
            fn[(2,)](*args)
            torch.testing.assert_close(out, (x.float()@y.float()).half())


class ExtensionABI(unittest.TestCase):
    def test_unknown_sources_never_compile(self):
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d)/f for f in ("fused_bias_act.cpp", "fused_bias_act_kernel.cu")]
            for path in files:
                path.write_text("// unknown version")
            with self.assertRaises(Unsupported):
                extension_ops.load("fused", files)

    def test_bias_activation(self):
        with session("cpu"):
            x = torch.randn(2,3,4,5)
            bias = torch.randn(3)
            empty = x.new_empty(0)
            actual = extension_ops.fused_bias_act(x, bias, empty, 3, 0, .3, 2.)
            torch.testing.assert_close(actual, F.leaky_relu(x + bias[None,:,None,None], .3)*2)
            with self.assertRaises(Unsupported):
                extension_ops.fused_bias_act(x, bias, empty, 3, 1, .3, 2.)

    def test_filter_axes_and_crop(self):
        with session("cpu"):
            x = torch.randn(2,3,4,2)
            kernel = torch.randn(2,3)
            actual = extension_ops.upfirdn2d(x, kernel, 2, 3, 3, 2, -1, 2, 1, 0)
            expanded = torch.zeros(2,9,8,2)
            expanded[:,::3,::2] = x
            padded = F.pad(expanded[:,:,1:], (0,0,0,2,1,0))
            patches = padded.unfold(1,2,2).unfold(2,3,3)
            torch.testing.assert_close(actual, (patches * kernel.flip(0,1)).sum((-1,-2)))


class BlockFP8(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_codes_and_ties(self):
        with session("mps"):
            codes = torch.arange(256, dtype=torch.uint8)
            values = codes.view(torch.float8_e4m3fn).float()
            mid = (values[:126]+values[1:127])*.5
            probe = torch.cat([values,mid,-mid,torch.tensor([464.,-464.,465.,-465.])])
            padded = F.pad(probe.to("mps"), (1,1))
            result = fp8.encode(padded[1:-1])
            self.assertTrue(torch.equal(result.view(torch.uint8).cpu(),probe.to(torch.float8_e4m3fn).view(torch.uint8)))
            x = F.pad(codes.to("mps"), (3,1))[3:-1].view(torch.float8_e4m3fn)
            torch.testing.assert_close(fp8.decode(x).cpu(), values, rtol=0, atol=0, equal_nan=True)

    def test_block_tail_and_guards(self):
        with session("cpu"):
            weight = torch.randn(133,129).to(torch.float8_e4m3fn)
            scale = torch.rand(2,2)
            expanded = scale.repeat_interleave(128,0).repeat_interleave(128,1)[:133,:129]
            torch.testing.assert_close(fp8.weight_dequant(weight,scale),weight.float()*expanded)
            for x,s in ((weight,scale[:1]),(weight.float(),scale),(weight.T,scale)):
                with self.assertRaises(Unsupported):
                    fp8.weight_dequant(x,s)
            with self.assertRaises(Unsupported):
                fp8.act_quant(torch.ones(129))
            with self.assertRaises(Unsupported):
                fp8.act_quant(torch.ones(128),scale_fmt="int8")
