"""Boundary checks for the physical device reference work."""

import sys
import unittest

import torch

from metalport.peer import Link, pack, unpack
from metalport.runtime import Unsupported
from metalport.trt_source import LinearPlugin


class PeerChecks(unittest.TestCase):
    def test_packet(self):
        x = torch.arange(12, dtype=torch.float32).view(3, 4).T
        self.assertTrue(torch.equal(x, unpack(pack(x), x.shape, "cpu")))
        for bad in (x.double(), x.int(), torch.empty(12001)):
            with self.assertRaises(ValueError):
                pack(bad)
        for text, shape in [
            (pack(x), (2, 4)),
            ("*", (1,)),
            ("", (True,)),
            (pack(torch.tensor([float("nan")])), (1,)),
        ]:
            with self.assertRaises(ValueError):
                unpack(text, shape, "cpu")

    def link(self, body, timeout=5):
        command = [
            sys.executable,
            "-u",
            "-c",
            "import json,sys,time\nfor line in sys.stdin:\n d=json.loads(line);" + body,
        ]
        link = Link(command, timeout=timeout)
        self.addCleanup(link.close)
        return link

    def test_sequence(self):
        link = self.link(
            "print(json.dumps(dict(tag=d['tag'],seq=d['seq'],value=d['op'])))"
        )
        with self.assertRaises(ValueError):
            link.send("oversized", x="a" * 4096)
        for i in range(3):
            link.send(i)
            with self.assertRaises(RuntimeError):
                link.send(i)
            self.assertEqual(link.read(), i)
            self.assertEqual(link.seq, i + 1)
            with self.assertRaises(RuntimeError):
                link.read()

    def test_fail_closed(self):
        for body, error in [
            ("print(json.dumps(dict(tag=d['tag'],seq=True,value=0)))", ValueError),
            ("print(json.dumps(dict(tag='old',seq=0,value=0)))", ValueError),
            ("print(json.dumps(dict(tag=d['tag'],seq=1,value=0)))", ValueError),
            ("sys.exit(0)", EOFError),
            ("time.sleep(0.25);sys.exit(0)", TimeoutError),
        ]:
            link = self.link(body, 0.1 if error is TimeoutError else 5)
            link.send("load")
            with self.assertRaises(error):
                link.read()
            with self.assertRaises(RuntimeError):
                link.send("load")

    def test_plugin_identity(self):
        src = {("reviewed", "example", "1"): ("code", "a", "b")}
        desc = dict(
            namespace="reviewed",
            name="example",
            version="1",
            source="x",
            workspace="one float32 per element",
        )
        for patch in [
            {},
            {"namespace": "foreign"},
            {"version": "2"},
            {"extra": "x"},
            {"source": False},
            {"workspace": "unknown"},
        ]:
            with self.assertRaises(Unsupported):
                LinearPlugin({**desc, **patch}, sources=src)


@unittest.skipUnless(torch.backends.mps.is_available(), "Requires MPS")
class CompilerChecks(unittest.TestCase):
    @torch.inference_mode()
    def test_mask_and_subnormal(self):
        from benchmarks.field.rtx.kernels import lanes, math_calls, atomic

        self.assertEqual(len(lanes("mps")), 28)
        self.assertEqual(len(atomic("mps", True)), 20)
        values = math_calls("mps")
        self.assertGreater(values["exp_bits"][6], 0)
        self.assertEqual(values["exp_bits"][7], 0)

    def test_math_overloads_dont_narrow(self):
        from metalport.compiler.frontend import cuda

        for dtype in ("double", "int"):
            for op in ("exp", "abs"):
                code = f'extern "C" __global__ void f({dtype} *x) {{ x[0] = std::{op}(x[0]); }}'
                with self.assertRaises(Unsupported):
                    cuda(code, "f")

    @torch.inference_mode()
    def test_inline_permute(self):
        from metalport.compiler import from_llvm

        ir = """define ptx_kernel void @perm(ptr addrspace(1) %dst,
          ptr addrspace(1) %scratch,ptr addrspace(1) %profile) {
          %i=call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
          %p=getelementptr i32,ptr addrspace(1) %dst,i32 %i
          %x=call i32 asm "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r"(i32 128,i32 1,i32 4232)
          store i32 %x,ptr addrspace(1) %p
          ret void
        }
        declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()"""
        out = torch.zeros(32, device="mps", dtype=torch.int32)
        from_llvm(ir, "perm", triton_warps=1).launch((1,), (32,), (out,), full=True)
        self.assertTrue(out.eq(0x0080FFFF).all())
        for malformed in (
            ir.replace("i32 128", "i64 128"),
            ir.replace("prmt.b32", "prmt.b64"),
        ):
            with self.assertRaises(Unsupported):
                from_llvm(malformed, "perm", triton_warps=1)
