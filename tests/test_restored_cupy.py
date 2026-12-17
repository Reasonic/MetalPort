"""Regression tests for the CuPy caller and compiler extensions."""

import importlib.util
import math
import shutil
import unittest

import torch

from metalport.compiler import cuda
from metalport.compiler.textures import LinearTexture
from metalport.runtime import Unsupported


def build(params, body):
    return cuda(
        'extern "C" __global__ void probe('
        + params
        + "){int i=threadIdx.x;"
        + body
        + "}",
        "probe",
    )


@unittest.skipUnless(
    torch.backends.mps.is_available()
    and shutil.which("clang++")
    and importlib.util.find_spec("llvmlite"),
    "MPS compiler",
)
class Compiler(unittest.TestCase):
    @torch.inference_mode()
    def test_table_rollback(self):
        op = build("float **out,const float **src", "out[0][i]=src[0][i];")
        x = torch.ones(8, device="mps")
        y = torch.zeros_like(x)
        for dest, src in (
            ((y,), (x[:4],)),
            ((y,), (y,)),
            ((y,), x.long()),
            ((y,), (x.int(),)),
        ):
            with self.assertRaises(Unsupported):
                op.launch((1,), (8,), (dest, src))
            self.assertEqual(y.count_nonzero().item(), 0)
        op.launch((1,), (8,), ((y,), (x,)))
        torch.testing.assert_close(x.cpu(), y.cpu())

    @torch.inference_mode()
    def test_texture_contract(self):
        op = build(
            "cudaTextureObject_t tex,float *y", "y[i]=tex1D<float>(tex,float(i));"
        )
        x = torch.arange(1.0, 5.0, device="mps")
        y = torch.zeros_like(x)
        for bad in (
            x,
            LinearTexture(x, False, "mirror"),
            LinearTexture(x.int(), False, "clamp"),
        ):
            with self.assertRaises(Unsupported):
                op.launch((1,), (4,), (bad, y))
        op.launch((1,), (4,), (LinearTexture(x, False, "border"), y))
        torch.testing.assert_close(y.cpu(), torch.arange(4.0) + 0.5)

    @torch.inference_mode()
    def test_double_rollback(self):
        op = build("double *x", "x[i]*=2.;")
        for v in (0.0, math.inf, 5e-324, 1e308):
            data = torch.tensor([2.0, v], dtype=torch.float64).view(torch.int64)
            buf = data.to("mps")
            if v == 0.0:
                op.launch((1,), (2,), (buf,))
                data[0] = torch.tensor(4.0, dtype=torch.float64).view(torch.int64)
            else:
                with self.assertRaisesRegex(Unsupported, "wide arithmetic range"):
                    op.launch((1,), (2,), (buf,))
            torch.testing.assert_close(data, buf.cpu(), rtol=0, atol=0)

    @torch.inference_mode()
    def test_double_rounding(self):
        x = torch.randn(
            3, 128, dtype=torch.float64, generator=torch.Generator().manual_seed(153)
        )
        a, b, c = x
        probes = [("a[i]/b[i]+c[i]", a / b + c)]
        if hasattr(math, "fma"):
            probes.append(
                (
                    "fma(a[i],b[i],c[i])",
                    torch.tensor(
                        [math.fma(*row) for row in x.T.tolist()], dtype=torch.float64
                    ),
                )
            )
        for expr, expected in probes:
            op = build(
                "const double *a,const double *b,const double *c,double *y",
                "y[i]=" + expr + ";",
            )
            y = torch.zeros_like(a, device="mps", dtype=torch.int64)
            op.launch((1,), (128,), (*(t.view(torch.int64).to("mps") for t in x), y))
            torch.testing.assert_close(
                y.cpu(), expected.view(torch.int64), rtol=0, atol=0
            )

    @torch.inference_mode()
    def test_grouped_parameters(self):
        count = 32
        decl = ",".join(f"const float *a{i}" for i in range(count))
        expr = "+".join(f"a{i}[i]" for i in range(count))
        op = build(decl + ",float *out", "out[i]=" + expr + ";")
        self.assertTrue(op.grouped_inputs)
        y = torch.zeros(4, device="mps")
        args = [torch.full((j + 4,), float(j), device="mps") for j in range(count)]
        op.launch((1,), (4,), (*args, y))
        torch.testing.assert_close(y.cpu(), torch.full((4,), float(sum(range(count)))))
        args[4] = args[4][:3]
        with self.assertRaises(Unsupported):
            op.launch((1,), (4,), (*args, y))

    @torch.inference_mode()
    def test_narrow_cas_rollback(self):
        op = build(
            "unsigned long long *slots, const unsigned long long *keys",
            "atomicCAS(slots+i,~0ULL,keys[i]);",
        )
        slots = torch.full((2,), -1, dtype=torch.int64, device="mps")
        for v in (2**32 - 1, 2**32, -2):
            keys = torch.tensor([13, v], dtype=torch.int64, device="mps")
            with self.assertRaises(Unsupported):
                op.launch((1,), (2,), (slots, keys))
            self.assertEqual(slots.cpu().tolist(), [-1, -1])
        valid = torch.tensor([0, 2**32 - 2], dtype=torch.int64, device="mps")
        op.launch((1,), (2,), (slots, valid))
        self.assertEqual(slots.cpu().tolist(), valid.cpu().tolist())

    def test_skipahead_rejected(self):
        with self.assertRaises(Unsupported):
            build(
                "float *out",
                "curandState s; curand_init(i,1,0,&s);out[i]=curand_uniform(&s);",
            )
