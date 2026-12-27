"""Packed byte dot products, tails, mixed signs and byte selectors."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch
import metalport
from metalport import cupy_ops as cp
from metalport.compiler import cuda, use_compiler
from benchmarks.field.packed_dot import program, fixture


@unittest.skipUnless(torch.backends.mps.is_available() and importlib.util.find_spec("llvmlite"),
                     "MPS and LLVM required")
class Packed(unittest.TestCase):
    @torch.inference_mode()
    def test_cuda(self):
        for i in range(4):
            unsigned = bool(i & 1)
            op = cuda(program(unsigned, i >= 2), "packed")
            args, ref = fixture(257, 23571, unsigned, unsigned)
            dst = torch.full((259,), 73, device="mps", dtype=torch.int32)
            op.launch((3,), (128,), (*args, dst[1:-1], 257), full=True)
            self.assertTrue(torch.equal(dst[1:-1].cpu(), ref))
            self.assertEqual((dst[0].item(), dst[-1].item()), (73, 73))

    @torch.inference_mode()
    def test_permute(self):
        source = """extern "C" __global__ void select_bytes(unsigned *dst) {
            unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
            dst[i]=__byte_perm(0x01234567u,0x89abcdefu,i);
        }"""
        y = torch.empty(65536, dtype=torch.int32, device="mps")
        cuda(source, "select_bytes").launch((512,), (128,), (y,), full=True)
        indices = torch.arange(len(y), dtype=torch.long)
        data = torch.tensor([0x67,0x45,0x23,0x01,0xef,0xcd,0xab,0x89])
        want = sum(data[(indices >> (4*i)) & 7] << (8*i) for i in range(4))
        self.assertTrue(torch.equal(y.cpu(), want.int()))

    @torch.inference_mode()
    def test_ptx(self):
        from benchmarks.field.two_devices.packed import PTX as source
        with tempfile.TemporaryDirectory() as folder, use_compiler(), metalport.enable("mps"):
            path = Path(folder) / "test.ptx"
            for flags in ("ss", "su", "us", "uu", "perm"):
                args, expected = fixture(256, 768, flags[0]=="u", flags[1]=="u")
                code = f"dp4a.{flags[0]}32.{flags[1]}32"
                if flags == "perm":
                    code = "prmt.b32"
                    words = [t.cpu().long() for t in args]
                    a, b, c = words
                    expected = torch.zeros_like(a)
                    for i in range(4):
                        sel = (c >> (4*i)) & 15
                        byte = (torch.where(sel & 4 == 0, a, b) >> ((sel & 3)*8)) & 255
                        expected |= torch.where(sel < 8, byte, (byte >> 7)*255) << (8*i)
                    expected = expected.int()
                path.write_text(source.replace("OPCODE", code))
                dst = torch.empty_like(args[0])
                fn = cp.RawModule(path=str(path)).get_function("op")
                fn((1,), (256,), tuple(map(cp.asarray, (*args, dst))))
                self.assertTrue(torch.equal(dst.cpu(), expected))
