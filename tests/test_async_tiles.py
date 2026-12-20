"""Checked lane-local copies in trusted Triton exports."""

import importlib.util
import unittest

import torch
from metalport.compiler.session import TritonKernel
from metalport.runtime import Unsupported

IR = """
@global_smem = external addrspace(3) global [0 x i8], align 16
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.cp.async.commit.group()
declare void @llvm.nvvm.cp.async.wait.group(i32)
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)

define ptx_kernel void @move(ptr addrspace(1) %a, ptr addrspace(1) %out, i32 %size, ptr addrspace(1) %tmp, ptr addrspace(1) %profile) {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %offset = mul i32 %tid, 16
  %src = getelementptr i8, ptr addrspace(1) %a, i32 %offset
  %dst = getelementptr i8, ptr addrspace(3) @global_smem, i32 %offset
  call void asm sideeffect "cp.async.cg.shared.global [ $0 + 0 ], [ $1 + 0 ], 0x10, $2;", "r,l,r"(ptr addrspace(3) %dst, ptr addrspace(1) %src, i32 %size)
  call void @llvm.nvvm.cp.async.commit.group()
  call void @llvm.nvvm.cp.async.wait.group(i32 0)
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %reverse = sub i32 496, %offset
  %slot = getelementptr i8, ptr addrspace(3) @global_smem, i32 %reverse
  %word = load i32, ptr addrspace(3) %slot
  %result = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %word, ptr addrspace(1) %result
  ret void
}
"""


def plan(ir=IR, shared=512, aligned=("a",)):
    return TritonKernel(
        dict(
            version="3.5.1",
            name="move",
            args=[["a", "*fp16"], ["out", "*i32"], ["size", "i32"]],
            warps=1,
            constants={},
            llvm=ir,
            shared=shared,
            divisible_by_16=list(aligned),
        )
    )


@unittest.skipUnless(importlib.util.find_spec("llvmlite"), "LLVM")
class Compile(unittest.TestCase):
    def test_guards(self):
        for arg in (
            dict(shared=0),
            dict(shared=23042),
            dict(ir=IR.replace("wait.group(i32 0)", "wait.group(i32 8)")),
            dict(ir=IR.replace("0x10,", "0x20,")),
            dict(aligned=["missing"]),
            dict(aligned=["a", "a"]),
        ):
            with self.subTest(arg=arg), self.assertRaises(Unsupported):
                plan(**arg)
        plan()
        plan(shared=23040)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
    @torch.inference_mode()
    def test_masked_reversed(self):
        src = torch.arange(256, dtype=torch.float16, device="mps")
        out = torch.full((32,), -1, dtype=torch.int32, device="mps")
        for size in (512, 23040):
            kernel = plan(shared=size)[(1,)]
            kernel(src, out, 16)
            ref = src.cpu().view(torch.int32).reshape(32, 4)[:, 0].flip(0)
            self.assertTrue(torch.equal(out.cpu(), ref))
            kernel(src[:1], out, 0)
            self.assertFalse(out.any())
            for x, count in ((src, 7), (src, -1), (src[:-1], 16), (src[1:], 0)):
                out.fill_(39)
                with self.assertRaises(Unsupported):
                    kernel(x, out, count)
                self.assertTrue((out == 39).all())
            with self.assertRaises(Unsupported):
                plan(shared=size, aligned=["size"])[(1,)](src, out, 8)
            self.assertTrue((out == 39).all())
