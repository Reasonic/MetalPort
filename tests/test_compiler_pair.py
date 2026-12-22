"""Guards and generalization checks for the paired source and LLVM panel."""

import ast
import unittest
from importlib.util import find_spec

import torch

from metalport.compiler import TritonKernel, cuda
from metalport.compiler.block_ops import BlockKernel, bind_tiles
from metalport.compiler.frontend import _source
from metalport.compiler.lane_layout import Prefix, Range, segments
from metalport.runtime import Unsupported


class Static(unittest.TestCase):
    def test_continued_expression(self):
        self.assertEqual(_source("int n = " + chr(92) + "\n 1;"), "int n =  1;")
        for tail in ["#define B 1", "%:include <x>", '_Pragma("x")']:
            with self.assertRaises(Unsupported):
                _source("int n = " + chr(92) + "\n " + tail)

    def test_constant_macros(self):
        for arg in ("sqrtf(2.0f / M_PI)", "expf(1.0f + M_PI)", "logf(7)"):
            text = "#define SCALE " + arg
            self.assertEqual(_source(text), text)
        for arg in (
            "sqrtf(user())",
            "sqrtf(A)",
            "sqrtf(2.) #include <x>",
            "sqrtf(2.0f /*x*/ 3.)",
        ):
            with self.assertRaises(Unsupported):
                _source("#define SCALE " + arg)

    def test_active_addresses(self):
        mask = Range(8, 8).prefix(11)
        self.assertEqual(segments(Range(16, 8, 2), mask, 1, 22), ((0, 17, 3, 2),))
        self.assertEqual(
            segments(Range(4, 8, 1, 5), mask, 0, 5), ((0, 4, 1, 1), (1, 0, 2, 1))
        )
        self.assertFalse(segments(Range(4, 8), Prefix(8, 0), -30, 1))
        for bad in [None, Prefix(8, 4), Prefix(4, 2)]:
            with self.assertRaises(Unsupported):
                segments(Range(16, 8, 2), bad, 1, 22)
        with self.assertRaises(Unsupported):
            Range(2**31 - 1, 2)

    def test_reject_decorator_code(self):
        for text in [
            "@triton.jit(foo=3)",
            "@triton.jit(do_not_specialize=run())",
            "@triton.jit(do_not_specialize=['missing'])",
        ]:
            with self.assertRaises(Unsupported):
                BlockKernel(ast.parse(text + "\ndef f(x): pass").body[0])


MOVE = """
@triton.jit
def move(a, b, n, pitch, mod, tile: tl.constexpr):
    idx = tl.program_id(0)*tile+tl.arange(0,tile)
    value = tl.load(a + idx%mod, mask=idx<n, other=0.)
    tl.store(b+idx*pitch, value, mask=idx<n)
"""


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
class Lanes(unittest.TestCase):
    @torch.inference_mode()
    def test_pitched_wrap(self):
        x = torch.arange(5, device="mps", dtype=torch.float32)
        y = torch.full((50,), -91.0, device="mps")
        fn = BlockKernel(ast.parse(MOVE).body[0])
        fn[(4,)](x, y, 17, 3, 5, 8)
        expected = torch.full((50,), -91.0)
        expected[::3] = torch.arange(17) % 5 + 0.0
        self.assertTrue(torch.equal(y.cpu(), expected))

    @torch.inference_mode()
    def test_grid_rejects_before_write(self):
        x = torch.arange(5, device="mps", dtype=torch.float32)
        y = torch.full((16,), -91.0, device="mps")
        for code, n in [
            (MOVE, 17),
            (MOVE.replace("idx*pitch", "idx%mod"), 16),
            (MOVE.replace(", other=0.", ""), 15),
            (MOVE.replace("idx<n)", "idx<17)"), 17),
        ]:
            with self.assertRaises(Unsupported):
                BlockKernel(ast.parse(code).body[0])[(3,)](x, y, n, 1, 5, 8)
            self.assertTrue((y == -91).all())

    @torch.inference_mode()
    def test_tuning_disagreement(self):
        src = """@triton.autotune(configs=[triton.Config({'tile':8}),triton.Config({'tile':16})],key=['n'])
""" + MOVE.lstrip().replace("value, mask", "value+tile, mask")
        fn = bind_tiles(ast.parse(src).body[0])
        x = torch.ones(4, device="mps")
        y = torch.full((12,), -91.0, device="mps")
        with self.assertRaisesRegex(Unsupported, "disagree"):
            fn[lambda meta: (16 // meta["tile"],)](x, y, 11, 1, 4)
        self.assertTrue((y == -91).all())
        self.assertFalse(fn.cache)


COOP = """
#include <cooperative_groups.h>
extern "C" __global__ void ranks(float* output,const float* bias) {
    namespace cg=cooperative_groups;
    auto group=cg::this_thread_block();
    auto warp=cg::tiled_partition<32>(group);
    unsigned ix=group.thread_rank();
    float hint=__ldcs(bias+ix);
    __stcs(output+ix, hint + warp.thread_rank()+100*warp.meta_group_rank()+1000*warp.meta_group_size());
}
"""

SHFL = """
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.shfl.sync.MODE.i32(i32,i32,i32,i32)
define ptx_kernel void @shift(ptr addrspace(1) %o, ptr addrspace(1) %tmp, ptr addrspace(1) %prof) {
  %x = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %y = call i32 @llvm.nvvm.shfl.sync.MODE.i32(i32 -1, i32 %x, i32 3, i32 LIMIT)
  %p = getelementptr i32, ptr addrspace(1) %o, i32 %x
  store i32 %y, ptr addrspace(1) %p
  ret void
}
"""


def shfl(mode, limit):
    return TritonKernel(
        dict(
            version="3.5.1",
            name="shift",
            args=[["o", "*i32"]],
            constants={},
            warps=1,
            llvm=SHFL.replace("MODE", mode).replace("LIMIT", str(limit)),
        )
    )


@unittest.skipUnless(
    find_spec("llvmlite") and torch.backends.mps.is_available(), "Metal compiler"
)
class Native(unittest.TestCase):
    @torch.inference_mode()
    def test_replicated_triton_lanes(self):
        from metalport.compiler.frontend import from_llvm

        ir = r"""
        declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
        define ptx_kernel void @increment(ptr addrspace(1) %x, ptr addrspace(1) %tmp, ptr addrspace(1) %prof) {
          %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
          %lo = and i32 %tid, 15
          %p = getelementptr float, ptr addrspace(1) %x, i32 %lo
          %v = call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0, ptr addrspace(1) %p, i1 true)
          %x0 = bitcast i32 %v to float
          %x1 = fadd float %x0, 1.0
          %out = bitcast float %x1 to i32
          %hi = and i32 %tid, 112
          %live = icmp eq i32 %hi, 0
          %valid = icmp ult i32 %lo, 13
          %write = and i1 %valid, %live
          call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %out, ptr addrspace(1) %p, i1 %write)
          ret void
        }"""

        def compile_ir(text):
            return from_llvm(text, "increment", triton_warps=4)

        op = compile_ir(ir)
        self.assertIn("if(lane.x>=16u) return;", op.source)
        x = torch.arange(16, device="mps", dtype=torch.float32)
        expected = x.cpu()
        expected[:13] += 1
        op.launch((1,), (128,), (x,))
        self.assertTrue(torch.equal(x.cpu(), expected))
        # Neither duplicate writers nor inter-program aliases are safe.
        duplicate = compile_ir(ir.replace("%tid, 112", "%tid, 96"))
        for candidate, grid in ((duplicate, 1), (op, 2)):
            with self.assertRaisesRegex(Unsupported, "overlapping writes"):
                candidate.launch((grid,), (128,), (x,))
            self.assertTrue(torch.equal(x.cpu(), expected))
        # Reading a non-replicated address may fault even on a nonwriting lane.
        dependent = compile_ir(ir.replace("%x, i32 %lo", "%x, i32 %tid"))
        with self.assertRaisesRegex(Unsupported, "out of bounds"):
            dependent.launch((1,), (128,), (x,))
        self.assertTrue(torch.equal(x.cpu(), expected))
        for bad in (ir.replace("%tid, 15", "%tid, 31"), ir.replace("and i1", "or i1")):
            self.assertNotIn("if(lane.x>=16u) return;", compile_ir(bad).source)

    @torch.inference_mode()
    def test_ranks(self):
        fn = cuda(COOP, "ranks")
        x = torch.arange(128, device="mps", dtype=torch.float32)
        y = torch.full_like(x, -91)
        fn.launch((1,), (8, 4, 4), [y, x], full=True)
        i = torch.arange(128)
        self.assertTrue(
            torch.equal(y.cpu(), i.float() + i % 32 + 100 * (i // 32) + 4000)
        )
        y.fill_(-91)
        with self.assertRaises(Unsupported):
            fn.launch((1,), (33,), [y, x])
        self.assertTrue((y == -91).all())

    @torch.inference_mode()
    def test_clamps(self):
        x = torch.arange(32, dtype=torch.int32)
        y = torch.empty_like(x, device="mps")
        for mode, limit, ref in [
            ("up", 0, torch.where(x >= 3, x - 3, x)),
            ("down", 31, torch.where(x < 29, x + 3, x)),
            ("idx", 31, torch.full_like(x, 3)),
        ]:
            shfl(mode, limit)[(1,)](y)
            self.assertTrue(torch.equal(y.cpu(), ref))
            with self.assertRaises(Unsupported):
                shfl(mode, 15)


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
class InPlace(unittest.TestCase):
    @torch.inference_mode()
    def test_snapshot_and_reject_aliases(self):
        source = """@triton.jit
def update(x, backup):
    i = tl.program_id(0)*8+tl.arange(0,8)
    old = tl.load(x+i)
    tl.store(x+i,old+1.)
    tl.store(backup+i,old)
"""
        x = torch.arange(24, dtype=torch.float32, device="mps")
        backup = torch.full_like(x, -99)
        before = x.cpu()

        def compile_update(text):
            return BlockKernel(ast.parse(text).body[0])[(2,)]

        for code in [
            source.replace("x+i,", "x+i+1,"),
            source.replace("x+i)", "x+i+1)"),
            source.replace("backup+i,old", "backup+i,tl.load(x+i)"),
            source.replace("0)*8", "0)*4"),
        ]:
            with self.assertRaises(Unsupported):
                compile_update(code)(x, backup)
            self.assertTrue(torch.equal(x.cpu(), before))
            self.assertTrue((backup == -99).all())
        with self.assertRaises(Unsupported):
            compile_update(source)(x, x)
        self.assertTrue(torch.equal(x.cpu(), before))
        compile_update(source)(x, backup)
        self.assertTrue(torch.equal(x[:16].cpu(), before[:16] + 1))
        self.assertTrue(torch.equal(backup[:16].cpu(), before[:16]))
        self.assertTrue(torch.equal(x[16:].cpu(), before[16:]))
        self.assertTrue((backup[16:] == -99).all())

    @torch.inference_mode()
    def test_leaf_helpers(self):
        from metalport.compiler.block_ops import device_helpers
        from metalport.compiler.jit import _definitions

        text = """@triton.jit
def activation(t):
    return tl.sigmoid(t)*t
@triton.jit
def recurse(t):
    return recurse(t)
@triton.jit
def memory(t):
    return tl.load(t)
@triton.jit
def main(x,y):
    i=tl.arange(0,8)
    tl.store(y+i,activation(t=tl.load(x+i)))
"""
        definitions = _definitions(text)
        helpers = device_helpers(definitions)
        self.assertEqual(set(helpers), {"activation"})
        x = torch.arange(8, dtype=torch.float32, device="mps")
        y = torch.zeros_like(x)
        bind_tiles(definitions["main"], helpers)[(1,)](x, y)
        self.assertTrue(torch.equal(y, x.sigmoid() * x))
