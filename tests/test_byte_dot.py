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
        source = """.version 8.5
.target sm_89
.address_size 64
.visible .entry op(.param .u64 x,.param .u64 y,.param .u64 z,.param .u64 out){
.reg .b64 %rd<14>;
.reg .b32 %r<6>;
ld.param.u64 %rd10, [x];
ld.param.u64 %rd11, [y];
ld.param.u64 %rd12, [z];
ld.param.u64 %rd13, [out];
mov.u32 %r1, %tid.x;
mul.wide.u32 %rd5, %r1, 4;
cvta.to.global.u64 %rd1, %rd10;
add.u64 %rd6, %rd1, %rd5;
cvta.to.global.u64 %rd2, %rd11;
add.u64 %rd7, %rd2, %rd5;
cvta.to.global.u64 %rd3, %rd12;
add.u64 %rd8, %rd3, %rd5;
cvta.to.global.u64 %rd4, %rd13;
add.u64 %rd9, %rd4, %rd5;
ld.global.u32 %r2, [%rd6];
ld.global.u32 %r3, [%rd7];
ld.global.u32 %r4, [%rd8];
OPCODE %r5, %r2, %r3, %r4;
st.global.u32 [%rd9], %r5;
ret;
}
"""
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
