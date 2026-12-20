"""Unsigned counters, relaxed PTX word operations and storage checks."""

import importlib.util
import unittest
import shutil

import torch
from benchmarks.field.counters import PTX, extension, reference, signed, SOURCE
from metalport.compiler import cuda
from metalport.compiler.ptx import compile_module
from metalport.runtime import Unsupported

llvm = importlib.util.find_spec("llvmlite") is not None
clang = llvm and shutil.which("clang++")


@unittest.skipUnless(llvm, "LLVM")
class Compile(unittest.TestCase):
    def test_uncached_write(self):
        for op in ("inc.u32", "dec.u32", "cas.b32", "and.b32"):
            expr = PTX.replace("OP.u32", op).replace(
                "atom.global", "ld.global.nc.u32 %r9, [%rd7];\natom.global"
            )
            if "cas" in op:
                expr = expr.replace("[%rd7], %r1;", "[%rd7], %r1, %r2;")
            with self.subTest(op=op), self.assertRaises(Unsupported):
                compile_module(expr)

    @unittest.skipUnless(clang, "CUDA frontend")
    def test_invalid_cast(self):
        for expr in (
            "(unsigned int*)out.data_ptr<float>()",
            "(unsigned int*)out.data_ptr<long long>()",
        ):
            with self.subTest(expr=expr), self.assertRaises(Unsupported):
                extension("inc", expr)

    @unittest.skipUnless(clang, "CUDA frontend")
    def test_exclusive_storage(self):
        for use in ("cells[i]=i;", "result[i+1]=cells[i];"):
            with self.subTest(use=use), self.assertRaises(Unsupported):
                cuda(
                    SOURCE.replace("OP", "Inc").replace(
                        "result[i]=", use + "result[i]="
                    ),
                    "tickets",
                )


@unittest.skipUnless(llvm and torch.backends.mps.is_available(), "MPS + LLVM")
class Device(unittest.TestCase):
    @torch.inference_mode()
    def test_word_semantics(self):
        start = 0xFFFFFFFE
        for op, expected in (
            ("min.s32", -2),
            ("max.s32", 7),
            ("min.u32", 7),
            ("max.u32", -2),
            ("exch.b32", 7),
            ("add.s32", 5),
            ("add.u32", 5),
            ("and.b32", 6),
            ("or.b32", -1),
            ("xor.b32", -7),
            ("inc.u32", 0),
            ("dec.u32", 7),
            ("cas.b32", 7),
        ):
            text = PTX.replace("OP.u32", op)
            if op.startswith("cas"):
                text = text.replace("[%rd7], %r1;", "[%rd7], 0xfffffffe, %r1;")
            with self.subTest(op=op):
                launch = compile_module(text)[1].launch
                x = torch.full((32,), signed(start), device="mps", dtype=torch.int32)
                y = torch.zeros_like(x)
                launch((1,), (32,), (x, y, 7, 32))
                self.assertEqual(y.tolist(), [-2] * 32)
                self.assertEqual(x.tolist(), [expected] * 32)
                with self.assertRaises(Unsupported):
                    launch((1,), (32,), (x[:31], y, 7, 32))
                self.assertEqual(y.tolist(), [-2] * 32)
                self.assertEqual(x.tolist(), [expected] * 32)

    @unittest.skipUnless(clang, "CUDA frontend")
    @torch.inference_mode()
    def test_shared(self):
        for method in ("Inc", "Dec"):
            op = cuda(
                'extern "C" __global__ void run(unsigned int* out){'
                "__shared__ unsigned int cells[2]; int i=threadIdx.x;"
                "if(i<2) cells[i]=0xfffffffeu; __syncthreads();"
                "out[i]=atomic" + method + "(cells+(i&1),0xffffffffu);"
                "__syncthreads();if(i<2) out[i+64]=cells[i];}",
                "run",
            )
            out = torch.empty(66, dtype=torch.int32, device="mps")
            op.launch((1,), (64,), (out,))
            tickets, last = reference(method.lower(), 2**32 - 2, 2**32 - 1, 32)
            for i in (0, 1):
                self.assertEqual(sorted(out[i:64:2].tolist()), tickets)
                self.assertEqual(out[64 + i].item(), last)

    @torch.inference_mode()
    def test_shared_ptx(self):
        for method in ("inc", "dec"):
            text = PTX.replace("OP", method).replace(
                ".reg .b32", ".shared .align 4 .b8 temporary[128];\n.reg .b32"
            )
            text = text.replace(
                "atom.global.",
                """mov.u64 %rd7, temporary;
add.s64 %rd7, %rd7, %rd6;
ld.global.u32 %r9, [%rd3];
st.shared.u32 [%rd7], %r9;
bar.sync 0;
atom.shared.""",
            ).replace(
                "st.global.u32",
                """bar.sync 0;
ld.shared.u32 %r8, [%rd7];
st.global.u32""",
            )
            x = torch.full((32,), -1, device="mps", dtype=torch.int32)
            y = torch.full_like(x, -2)
            plan = compile_module(text)[1]
            plan.launch((1,), (32,), (x, y, 7, 32))
            self.assertEqual(y.tolist(), [0 if method == "inc" else 7] * 32)
