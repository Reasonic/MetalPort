"""Contract and rejection tests for project-local Triton and xFormers routing."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from metalport.audit import inspect_source
from metalport.compat import prepare, run_script, transform
from metalport.runtime import Unsupported, session
from metalport.xops import LowerTriangularMask, memory_efficient_attention


VECTOR = """import triton
import triton.language as tl

@triton.jit
def gate(left, right, destination, count, TILE: tl.constexpr):
    base = tl.program_id(axis=0) * TILE
    indices = base + tl.arange(0, TILE)
    valid = indices < count
    first = tl.load(left + indices, mask=valid)
    second = tl.load(right + indices, mask=valid, other=0)
    value = tl.sigmoid(first.to(tl.float32)) * second - first
    tl.store(destination + indices, value, mask=valid)
"""


class VectorPrograms(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name)/"main.py"
        self.file.write_text(VECTOR)

    def kernel(self, text=VECTOR):
        self.file.write_text(text)
        namespace = {}
        exec(transform(self.file)[0], namespace)
        return namespace["gate"]

    def test_unchanged_script(self):
        text = VECTOR+"""
import torch
x = torch.arange(17, dtype=torch.float32, device="cuda")
y = x*2
out = torch.full((19,), -15., device="cuda")
grid = lambda meta: (triton.cdiv(x.numel(),meta["TILE"]),)
gate[grid](x, y, out[1:-1], x.numel(), TILE=8)
assert out[0] == out[-1] == -15
torch.testing.assert_close(out[1:-1], torch.sigmoid(x)*y-x)
"""
        self.file.write_text(text)
        self.assertEqual(prepare(self.file)["review_count"],0)
        old = sys.modules.get("triton")
        for placement in ("source","dynamic"):
            report = run_script(self.file,[],"cpu",placement=placement)
            self.assertEqual(report["calls"]["triton.pointwise/torch"],1)
            self.assertIs(sys.modules.get("triton"),old)
        self.assertEqual(self.file.read_text(),text)

    def test_reject_unknown_semantics(self):
        for old,new in [
            ("indices < count","indices <= count"),
            ("mask=valid)","mask=valid, eviction_policy='evict_last')"),
            ("tl.store","tl.atomic_add"),
            ("first.to(tl.float32)","tl.sum(first)"),
            ("tl.arange(0, TILE)","tl.arange(1, TILE)"),
            ("left + indices","left + indices + 1"),
            ("tl.program_id(axis=0)","tl.program_id(axis=1)"),
            ("tl.sigmoid","side_effect"),
            ("tl.store(destination", "tl.store(destination + indices, value, mask=valid)\n    tl.store(destination"),
            ("@triton.jit","@triton.autotune(configs=[])\n@triton.jit"),
            ("import triton\n","import triton\napi = triton.runtime\n"),
        ]:
            with self.subTest(new=new):
                self.file.write_text(VECTOR.replace(old,new))
                plan = prepare(self.file)
                self.assertGreater(plan["review_count"],0)
                self.assertFalse(any(row["kind"]=="adapter" for row in plan["findings"]))

    def test_no_partial_writes(self):
        k = self.kernel()
        with session("cpu") as calls:
            x = torch.randn(4,4)
            out = torch.full_like(x,7)
            for grid,tensor,n,block in [((1,),x,16,8),((3,),x,16,8),((2,1),x,16,8),
                                        ((2,),x,15,8),((2,),x.T,16,8),((2,),out,16,8),
                                        ((2,),x.half(),16,8),((2,),x,16,9),((2,),x,2**31,8)]:
                with self.assertRaises(Unsupported):
                    k[grid](x,tensor,out,n,block)
                self.assertTrue((out==7).all())
            self.assertFalse(calls)

    def test_constexpr_guard(self):
        text = VECTOR.replace("TILE: tl.constexpr","TILE: tl.constexpr, WIDE: tl.constexpr")
        text = text.replace("    base =", "    if WIDE:\n        base = unknown()\n    else:\n        base =")
        k = self.kernel(text)
        with session("cpu"):
            x = torch.ones(3)
            y = torch.zeros(3)
            with self.assertRaises(Unsupported):
                k[(1,)](x,x,y,3,4,True)
            self.assertTrue((y==0).all())
            k[(1,)](x,x,y,3,4,False)
            torch.testing.assert_close(y,torch.sigmoid(x)-1)


class DenseAttention(unittest.TestCase):
    def test_upper_left_and_bias(self):
        with session("cpu") as calls:
            q = torch.randn(2,3,2,8)
            k = torch.randn(2,6,2,8)
            v = torch.randn(2,6,2,4)
            scores = (q.transpose(1,2) @ k.transpose(1,2).transpose(-2,-1)) * .4
            bias = torch.randn_like(scores)
            causal = torch.full_like(scores,-torch.inf).triu(diagonal=1)
            for mask,add in [(None,0),(bias,bias),(LowerTriangularMask(),causal)]:
                ref = ((scores+add).softmax(-1) @ v.transpose(1,2)).transpose(1,2)
                y = memory_efficient_attention(q,k,v,mask,scale=.4)
                torch.testing.assert_close(y,ref)
                flat = memory_efficient_attention(q[:,:,0],k[:,:,0],v[:,:,0],
                        mask[:,0] if mask is bias else mask,scale=.4)
                torch.testing.assert_close(flat,ref[:,:,0])
            self.assertEqual(calls["memory_efficient_attention/sdpa"],6)

    def test_unsupported(self):
        with session("cpu"):
            t = torch.randn(2,3,4,8)
            for kw in [dict(p=.3),dict(attn_bias=True),dict(attn_bias=torch.zeros(3,3)),
                       dict(output_dtype=torch.float16),dict(op="forced"),dict(scale=float("nan"))]:
                with self.assertRaises(Unsupported):
                    memory_efficient_attention(t,t,t,**kw)
            with self.assertRaises(Unsupported):
                memory_efficient_attention(t,t[:,:,:1],t[:,:,:1])

    def test_import_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"test.py"
            line = "from xformers.ops import memory_efficient_attention as fn, unbind, fmha"
            f.write_text(line+"\nassert fn is fmha.memory_efficient_attention")
            run_script(f,[],"cpu")
            text = "try:\n    "+line+"\nexcept ImportError:\n    pass\n"
            f.write_text(text)
            self.assertEqual(inspect_source(text)[1],text)
            for flag in ("0","1"):
                with patch.dict(os.environ,METALPORT_OPTIONAL_XFORMERS=flag):
                    routed = any(e["kind"]=="adapter" for e in prepare(f)["findings"])
                    self.assertEqual(routed,flag=="1")

    @unittest.skipUnless(torch.backends.mps.is_available(),"requires MPS")
    def test_mps_masks_and_layouts(self):
        with session("mps"):
            for nq, nk in [(3,6), (6,3), (1,6), (6,6)]:
                for heads in [(), (2,)]:
                    for width in (4,8,12):
                        q = torch.randn(2,nq,*heads,8)
                        k = torch.randn(2,nk,*heads,8)
                        v = torch.randn(2,nk,*heads,width)
                        bias = torch.randn(2,*heads,nq,nk)
                        for mask in (None,LowerTriangularMask(),bias):
                            y = memory_efficient_attention(*[t.to("mps") for t in (q,k,v)],
                                                           mask.to("mps") if mask is bias else mask)
                            self.assertEqual(y.device.type,"mps")
                            with session("cpu"):
                                expected = memory_efficient_attention(q,k,v,mask)
                            torch.testing.assert_close(y.cpu(),expected,atol=2e-5,rtol=2e-5)
