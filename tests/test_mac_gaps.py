"""Boundary tests for the Mac-only follow-up. Require real Metal launches."""

import ast
import unittest
from pathlib import Path

import torch

from benchmarks.field.gaps.shift import expected, vectors
from metalport.compiler.block_ops import BlockKernel
from metalport.compiler.extension import resolve
from metalport.compiler.frontend import cuda
from metalport.compiler.jit import _validated
from metalport.compiler.launch import run
from metalport.compiler.ptx import compile_module
from metalport.runtime import Unsupported, session

PTX = """
.version 8.5
.target sm_89
.address_size 64
.visible .entry shift(.param .u64 a, .param .u64 b, .param .u64 c, .param .u64 out)
{
.reg .b32 %r<6>;
.reg .b64 %rd<10>;
ld.param.u64 %rd1, [a];
ld.param.u64 %rd2, [b];
ld.param.u64 %rd3, [c];
ld.param.u64 %rd4, [out];
mov.u32 %r1, %tid.x;
mul.wide.u32 %rd5, %r1, 4;
add.s64 %rd6, %rd1, %rd5;
add.s64 %rd7, %rd2, %rd5;
add.s64 %rd8, %rd3, %rd5;
add.s64 %rd9, %rd4, %rd5;
ld.global.u32 %r2, [%rd6];
ld.global.u32 %r3, [%rd7];
ld.global.u32 %r4, [%rd8];
shf.DIR.MODE.b32 %r5, %r2, %r3, %r4;
st.global.u32 [%rd9], %r5;
ret;
}
"""


class Validate(unittest.TestCase):
    def test_stale_pointer(self):
        req = dict(
            source="@triton.jit\ndef kernel(x): pass",
            entry="kernel",
            signature=["*fp32"],
        )
        with self.assertRaisesRegex(Unsupported, "signature"):
            _validated(dict(constants={}, args=[["x", "*i32"]]), req)

    def test_bad_width(self):
        with self.assertRaises(Unsupported):
            compile_module(PTX.replace("DIR.MODE.b32", "l.wrap.b64"))


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
class MacTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(session("mps"))

    def test_shift(self):
        args = vectors()
        out = torch.zeros(128, device="mps", dtype=torch.int32)
        inputs = [v.to("mps") for v in args] + [out]
        for direction in "lr":
            for mode in ("wrap", "clamp"):
                src = PTX.replace("DIR", direction).replace("MODE", mode)
                builtin = (
                    "__funnelshift_" + direction + ("c" if mode == "clamp" else "")
                )
                raw = """extern "C" __global__ void shift(uint *a,uint *b,uint *c,uint *out){
                  int i=threadIdx.x;out[i]=FN(a[i],b[i],c[i]);}"""
                for plan in (
                    cuda(raw.replace("FN", builtin), "shift"),
                    compile_module(src)[1],
                ):
                    out.fill_(-42)
                    run(plan, (1,), (128,), inputs, full=True, shared_mem=0)
                    self.assertTrue(
                        torch.equal(out.cpu(), expected(args, direction, mode))
                    )

    def test_spill(self):
        src = """extern "C" __global__ void tile(const float *x,float *out){
           extern __shared__ float buf[];
           int i=threadIdx.x, b=blockIdx.x*32;
           buf[i+4064]=x[b+i];
           __syncthreads();
           out[b+i]=buf[4095-i];}"""
        plan = cuda(src, "tile")
        x = torch.arange(96, dtype=torch.float32, device="mps")
        out = torch.full_like(x, -33.0)
        for size in (16380, 16383, 32772):
            with self.assertRaises(Unsupported):
                run(plan, (3,), (32,), [x, out], full=True, shared_mem=size)
            self.assertTrue(torch.all(out == -33.0).item())
        for size in (16384, 32768):
            run(plan, (3,), (32,), [x, out], full=True, shared_mem=size)
            self.assertTrue(
                torch.equal(out.cpu(), x.cpu().view(3, 32).flip(1).flatten())
            )

    def test_block_atomic(self):
        src = """extern "C" __global__ void tickets(T *counter,T *out){
            int i=threadIdx.x, b=blockIdx.x;
            out[b*64+i]=atomicAdd_block(counter+b,(T)1);
        }"""
        for t, dtype in [
            ("int", torch.int32),
            ("uint", torch.int32),
            ("float", torch.float32),
        ]:
            plan = cuda(src.replace("T", t), "tickets")
            for _ in range(4):
                counter = torch.full((7,), 3, device="mps", dtype=dtype)
                output = torch.empty(448, device="mps", dtype=dtype)
                run(plan, (7,), (64,), [counter, output], full=False, shared_mem=0)
                self.assertEqual(counter.tolist(), [67] * 7)
                old = output.cpu().reshape(7, 64).sort(1).values
                self.assertTrue(torch.equal(old, torch.arange(3, 67).expand(7, 64)))

    def test_rejoin(self):
        src = """extern "C" __global__ void masks(int *out, int rounds){
            int i=threadIdx.x, x=0;
            for(int j=0;j<rounds;++j){
                if((i+j)%2) {
                    for(int k=0;k<=j;++k) x+=i+k;
                } else x-=1;
            }
            unsigned m=__activemask();
            out[i]=__ballot_sync(m,x>5);
        }"""
        plan = cuda(src, "masks")
        for n in (7, 17, 31, 32, 47, 64):
            out = torch.full((n,), -3, dtype=torch.int32, device="mps")
            run(plan, (1,), (n,), [out, 4], full=True, shared_mem=0)
            ref = []
            for base in range(0, n, 32):
                group = range(base, min(n, base + 32))
                x = [
                    sum(
                        sum(i + k for k in range(j + 1)) if (i + j) % 2 else -1
                        for j in range(4)
                    )
                    for i in group
                ]
                ref.extend([sum((v > 5) << k for k, v in enumerate(x))] * len(x))
            self.assertTrue(torch.equal(out.cpu(), torch.tensor(ref).int()))
        with self.assertRaises(Unsupported):
            bad = cuda(src.replace("__ballot_sync(m,", "__ballot_sync(1u,"), "masks")
            out.fill_(-3)
            run(bad, (1,), (n,), [out, 4], full=True, shared_mem=0)
        self.assertTrue(torch.all(out == -3).item())

    def test_block_stores(self):
        src = """@triton.jit
def tile(x,y):
    row=tl.program_id(0)*2
    a=tl.make_block_ptr(x,(4,4),(4,1),(row,0),(2,4),(1,0))
    b=tl.make_block_ptr(y,(4,4),(4,1),(row,0),(2,4),(1,0))
    tl.store(b,tl.load(a))
"""
        x = torch.arange(16, device="mps", dtype=torch.float32)
        y = torch.full_like(x, -33.0)

        def build(code):
            return BlockKernel(ast.parse(code).body[0])

        for code, grid in [
            (src, 3),
            (src.replace("row,0", "0,0"), 2),
            (src + "    v=tl.load(b)\n", 2),
        ]:
            with self.assertRaises(Unsupported):
                build(code)[(grid,)](x, y)
            self.assertTrue(torch.all(y == -33.0).item())
        with self.assertRaises(Unsupported):
            build(src)[(2,)](x, x)
        build(src)[(2,)](x, y)
        self.assertTrue(torch.equal(x, y))

    def test_sgemm_padding(self):
        text = Path("benchmarks/field/gaps/gemm.cu").read_text()
        fn = resolve("", text, ["project"], dict(extra_ldflags=["-lcublas"])).project
        a, b, c = [torch.randn(*shape) for shape in ((5, 6), (3, 8), (3, 7))]
        aa, bb, cc = [v.to("mps") for v in (a, b, c)]
        args = [4, 3, 5, 6, 8, 7, 0.75, -0.25, False, False]
        got = fn(aa, bb, cc, *args)
        target = c.clone()
        target[:, :4] = 0.75 * (b[:, :5] @ a[:, :4]) - 0.25 * c[:, :4]
        torch.testing.assert_close(got.cpu(), target)
        self.assertTrue(torch.equal(got.cpu()[:, 4:], c[:, 4:]))
        for index, value in ((3, 3), (4, 10), (5, 3), (6, 0.0)):
            bad = args.copy()
            bad[index] = value
            with self.assertRaises(Unsupported):
                fn(aa, bb, cc, *bad)
            self.assertTrue(torch.equal(cc.cpu(), c))
