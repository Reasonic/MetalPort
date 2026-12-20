"""Predicated relaxed atomics from upstream Triton scalar lane programs."""

import importlib.util
import unittest

import torch

from metalport.compiler.session import TritonKernel
from metalport.runtime import Unsupported

IR = r"""
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
define ptx_kernel void @scatter(ptr addrspace(1) %dst, ptr addrspace(1) %history, i32 %n, ptr addrspace(1) %tmp, ptr addrspace(1) %profile) {
  %i = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %valid = icmp slt i32 %i, %n
  %target = getelementptr i32, ptr addrspace(1) %dst, i32 %i
  %old = call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09@$3 atom.global.gpu.relaxed.add.u32 $0, [ $1 + 0 ], $2;", "=r,l,r,b"(ptr addrspace(1) %target, i32 7, i1 %valid)
  %out = getelementptr i32, ptr addrspace(1) %history, i32 %i
  store i32 %old, ptr addrspace(1) %out
  ret void
}
"""
WIDE = (
    IR.replace("getelementptr i32", "getelementptr i64")
    .replace("i32 asm", "i64 asm")
    .replace("mov.u32", "mov.u64")
    .replace("add.u32", "add.u64")
    .replace("=r,l,r,b", "=l,l,l,b")
    .replace("i32 7", "i64 4294967303")
    .replace("store i32", "store i64")
)


def plan(ir, kind="*i32", target=None):
    return TritonKernel(
        dict(
            version="3.5.1",
            name="scatter",
            warps=1,
            constants={},
            args=[["dst", target or kind], ["history", kind], ["n", "i32"]],
            llvm=ir,
            shared=0,
        )
    )


@unittest.skipUnless(importlib.util.find_spec("llvmlite"), "LLVM")
class AtomicLane(unittest.TestCase):
    def test_exact_forms_only(self):
        self.assertFalse(plan(IR).kernel.ordered_grid)
        self.assertTrue(plan(WIDE, "*i64").kernel.ordered_grid)
        with self.assertRaises(Unsupported):
            plan(IR, target="*fp32")
        for bad in (
            IR.replace(".gpu.", ".sys."),
            IR.replace("relaxed", "acq_rel"),
            IR.replace("0x0", "0x1"),
            IR.replace(" + 0", " + 4"),
            IR.replace("add.u32", "add.u64"),
            IR.replace(
                "ret void", "%x = load i32, ptr addrspace(1) %target\n  ret void"
            ),
        ):
            with self.subTest(code=bad), self.assertRaises(Unsupported):
                plan(bad)

    def test_no_cross_lane_ops_in_ordered_launch(self):
        code = "declare void @llvm.nvvm.barrier0()\n" + WIDE.replace(
            "ret void", "call void @llvm.nvvm.barrier0()\n  ret void"
        )
        with self.assertRaises(Unsupported):
            plan(code, "*i64")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
    @torch.inference_mode()
    def test_predicated_results_and_rollback(self):
        for code, kind, dtype, amount in (
            (IR, "*i32", torch.int32, 7),
            (WIDE, "*i64", torch.int64, 4294967303),
        ):
            with self.subTest(kind=kind):
                launch = plan(code, kind)[(1,)]
                dst = torch.arange(9, dtype=dtype, device="mps")
                old = torch.full((32,), 99, dtype=dtype, device="mps")
                launch(dst, old, 9)
                self.assertEqual(old.tolist(), list(range(9)) + [0] * 23)
                self.assertEqual(dst.tolist(), list(range(amount, amount + 9)))
                x, y = dst.clone(), old.clone()
                with self.assertRaisesRegex(Unsupported, "out of bounds"):
                    launch(dst, old, 10)
                self.assertTrue(torch.equal(x, dst) and torch.equal(y, old))
