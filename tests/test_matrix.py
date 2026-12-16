"""Verify loop variants, padded strides, shape guards and rejected programs."""
import tempfile
import unittest
from pathlib import Path

import torch

from metalport.compat import prepare, transform
from metalport.runtime import session, Unsupported
from validation.round23.fixtures import BATCH, MATRIX, PLAIN


class MatrixProducts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'project.py'

    def compile(self, text):
        self.path.write_text(text)
        self.assertEqual(prepare(self.path)['review_count'],0)
        mod = {}
        exec(transform(self.path)[0],mod)
        return mod['project']

    def check(self, device):
        gen = torch.Generator().manual_seed(108)
        with session(device) as counts:
            for src, fn in [(BATCH,torch.nn.functional.silu),(MATRIX,torch.relu),(PLAIN,lambda x:x),
                            (BATCH.replace('accum * tl.', 'tl.'),torch.sigmoid)]:
                kernel = self.compile(src)
                prefix = () if src==MATRIX else (3,)
                for dtype in (torch.float16,torch.bfloat16):
                    a = torch.randn(*prefix,45,19,generator=gen,dtype=dtype).to(device).transpose(-1,-2)
                    b = torch.randn(*prefix,45,53,generator=gen,dtype=dtype).to(device)[...,1:52:2]
                    storage = a.new_full((*prefix,26,21),-71)
                    out = storage[...,1:-1].transpose(-1,-2)
                    kernel[(2,2)+prefix](a,b,out,19,26,45,*a.stride(),*b.stride(),*out.stride(),16,16,32)
                    ref = fn(a.cpu().double() @ b.cpu().double()).to(dtype)
                    torch.testing.assert_close(out.cpu(),ref,rtol=.008,atol=.002)
                    self.assertTrue((storage.cpu()[...,[0,-1]]==-71).all())
            self.assertEqual(counts['triton.matrix/fp32'],8)

    def test_cpu(self):
        self.check("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(),"requires MPS")
    def test_mps(self):
        self.check("mps")

    def test_source_guards(self):
        for text in (BATCH.replace('k[None, :] < inner','k[None, :] <= inner'),
                     MATRIX.replace('other=0.', 'other=1.'), BATCH.replace('batch * cx','batch * ax'),
                     BATCH.replace('tl.sigmoid','tl.log'), MATRIX.replace('tl.dot(a, b)','tl.dot(b, a)'),
                     PLAIN.replace('tl.program_id(2)','tl.program_id(1)'),
                     PLAIN.replace('batch * ax', 'z * ax'), PLAIN.replace('tl.store','tl.atomic_add')):
            self.path.write_text(text)
            self.assertGreater(prepare(self.path)['review_count'],0)

    def test_launch_guards(self):
        kernel = self.compile(PLAIN)
        a = torch.ones(2,16,16,dtype=torch.float16)
        out = torch.full_like(a,22.)
        with session('cpu'):
            for dest,grid,step in [(a,(1,1,2),16),(out,(1,1,1),16),(out,(1,1,2),17),
                                   (out[:1].expand_as(out),(1,1,2),16),(out,(1,1),16)]:
                with self.assertRaises(Unsupported):
                    kernel[grid](a,a,dest,16,16,16,256,step,1,*a.stride(),*dest.stride(),16,16,16)
            self.assertTrue((out==22).all() and (a==1).all())
