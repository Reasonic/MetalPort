"""NVPTX launch constraints, guarded scalar operations and CUDA 12.8 ELF."""

import importlib.util
import unittest

import torch

from metalport.compiler import ptx, sass
from metalport.compiler.frontend import cuda
from metalport.runtime import Unsupported
from test_binary import cubin

COPY = """
.version 8.5
.target sm_89
.address_size 64
.global .align 1 .b8 msg[2] = {65};
.visible .entry run(
.param .u64 .ptr .global .align 1 x,
.param .u64 .ptr .global .align 1 y
)
.reqntid 32
{
.reg .pred %p<2>;
.reg .b32 %r<7>;
.reg .b64 %rd<6>;
ld.param.b64 %rd1, [x];
ld.param.b64 %rd2, [y];
mov.u32 %r1, %tid.x;
setp.lt.s32 %p1, %r1, 9;
mad.wide.s32 %rd3, %r1, 4, %rd1;
mad.wide.s32 %rd4, %r1, 4, %rd2;
mov.u64 %rd5, 0x0;
createpolicy.fractional.L2::evict_last.b64 %rd5, 1.0;
mov.u32 %r2, 0;
@%p1 ld.global.L1::evict_last.L2::cache_hint.b32 { %r2 }, [ %rd3 + 0 ], %rd5;
mov.b32 %r3, 0f40000000;
mul.f32 %r4, %r2, %r3;
@%p1 st.global.b32 [ %rd4 + 0 ], { %r4 };
ret;
}
"""


@unittest.skipUnless(importlib.util.find_spec("llvmlite"), "compiler required")
class Guarded(unittest.TestCase):
    def test_launch_abi(self):
        self.assertEqual(ptx.compile_module(COPY)[1].required_block, (32, 1, 1))
        for old, new in (
            ("reqntid 32", "reqntid 32,33"),
            ("reqntid 32", "reqntid 0"),
            ("reqntid 32", "reqntid 1,1,65"),
            ("reqntid 32", "reqntid 32\n.reqntid 32"),
            ("ret;", "mov.u64 %rd2, %rd5;\nret;"),
            ("ret;", "mov.u64 %rd2, msg;\nret;"),
            ("+ 0 ], %rd5;", "+ 0 ], %rd4;"),
            ("mov.u32 %r2, 0;", ""),
        ):
            with self.subTest(new=new), self.assertRaises(Unsupported):
                ptx.compile_module(COPY.replace(old, new))

    def test_cubin(self):
        raw = cubin(required_block=(16, 2, 1))
        text = sass.translate(raw)
        self.assertEqual(ptx._compile(text, True)[1].required_block, (16, 2, 1))
        for image in (
            cubin(required_block=(0, 1, 1)),
            cubin(required_block=(64, 32, 1)),
            raw[:20] + bytes([126]) + raw[21:],
            raw[:20] + bytes([129]) + raw[21:],
        ):
            with self.assertRaises(Unsupported):
                sass.translate(image)

    def test_preserve_write(self):
        identity = (
            'extern "C" __global__ void update(float* x) { x[threadIdx.x] *= 1.0f; }'
        )
        self.assertEqual(cuda(identity, "update").parameters, (("inout", "float"),))
        with self.assertRaises(Unsupported):
            cuda('extern "C" __global__ void update(float* x) {}', "update")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
    @torch.inference_mode()
    def test_masked_tail(self):
        _, plan, _ = ptx.compile_module(COPY)
        x = torch.arange(9, dtype=torch.float32, device="mps")
        y = torch.full_like(x, -1)
        with self.assertRaisesRegex(Unsupported, "required block"):
            plan.launch((1,), (16, 2), (x, y))
        self.assertTrue((y == -1).all())
        plan.launch((1,), (32,), (x.view(torch.int32), y.view(torch.int32)))
        self.assertTrue(torch.equal(y, x * 2))


@unittest.skipUnless(importlib.util.find_spec("llvmlite"), "compiler required")
class Contraction(unittest.TestCase):
    source = """
    extern "C" __global__ void residual(const float* x, const float* y, float* out) {
        int i=threadIdx.x;
        float prod=x[i]*y[i];
        out[i]=x[i]>0 ? prod-1.0f : 1.0f-prod;
    }
    """

    def test_contraction_options(self):
        from metalport.compiler.raw import raw_kernel

        with self.assertRaises(Unsupported):
            raw_kernel(self.source, "residual", ("--fmad=true", "--fmad=false"))
        with self.assertRaises(Unsupported):
            raw_kernel(self.source, "residual", ("--fmad=yes",))
        for options in ((), ("--fmad=false",)):
            self.assertNotIn(
                "=fma(", raw_kernel(self.source, "residual", options).source
            )

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @torch.inference_mode()
    def test_rounding(self):
        from metalport.compiler.raw import raw_kernel

        x = torch.tensor([1 + 2**-13], device="mps")
        y = torch.tensor([1 - 2**-13], device="mps")
        out = torch.full_like(x, 99)
        for expression, fused in (
            ("prod-1.0f", -(2**-26)),
            ("1.0f-prod", 2**-26),
            ("prod+(-1.0f)", -(2**-26)),
        ):
            source = self.source.replace("x[i]>0 ? prod-1.0f : 1.0f-prod", expression)
            for options, value in ((("--fmad=true",), fused), (("--fmad=false",), 0.0)):
                raw_kernel(source, "residual", options).launch((1,), (1,), (x, y, out))
                self.assertEqual(out.item(), value)
