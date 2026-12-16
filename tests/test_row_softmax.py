"""Numerical, isolation, indexing and launch tests for stable softmax lowering."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from metalport.compat import prepare, transform
from metalport.runtime import Unsupported, session
from validation.round24.fixtures import SINGLE, DENSE, CAUSAL, MULTI


class Rows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"soft.py"

    def compile(self,src):
        self.path.write_text(src)
        self.assertEqual(prepare(self.path)['review_count'],0)
        mod = {}
        exec(transform(self.path)[0],mod)
        return mod['normalize']

    def check(self,device):
        gen = torch.Generator().manual_seed(108)
        with session(device) as counts:
            for src in (DENSE,SINGLE,MULTI,CAUSAL):
                fn = self.compile(src)
                for dtype in (torch.float32,torch.float16,torch.bfloat16):
                    for n in (1,31,32,33,259):
                        data = torch.randn(5,n+2,generator=gen).to(dtype)
                        data[0,1] = 1e4
                        data[1,1:-1] = -1e4
                        data[2,-2] = 1e4
                        lens = torch.tensor([0,1,n//2,n,n+1],dtype=torch.int32)
                        x = data.to(device)[:,1:-1]
                        out = x.new_full((5,n+4),-3)
                        extra = [lens.to(device)] if src==MULTI else []
                        target = torch.zeros(5,n,dtype=torch.float64)
                        for i,row in enumerate(data[:,1:-1].double()):
                            m = min(n,int(lens[i]) if src==MULTI else i+1 if src==CAUSAL else n)
                            if m:
                                weights = (row[:m]-row[:m].max()).exp()
                                target[i,:m] = weights/weights.sum()
                        with patch("metalport.vector._SOFTMAX_ELEMENTS",63):
                            fn[(5,)](x,out[:,2:-2],*extra,n+2,n+4,n,512 if src==SINGLE else 32)
                        y = out.cpu()
                        self.assertTrue((y[:,[0,1,-2,-1]]==-3).all())
                        self.assertTrue(torch.isfinite(y).all())
                        torch.testing.assert_close(y[:,2:-2],target.to(dtype),atol=2e-6,rtol=.008)
                        self.assertTrue((y[:,2:-2][target==0]==0).all())
            self.assertEqual(sum(counts.values()),60)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'requires MPS')
    def test_mps(self):
        self.check('mps')

    def test_mutations(self):
        for s in (MULTI.replace('col < n,','col < width,',1), DENSE.replace('total +=','total -='),
                  MULTI.replace('mask=col < width','mask=col < n'),SINGLE.replace('rid * sx','rid * sy'),
                  DENSE.replace('0, width, TILE','0, width, 2 * TILE'), SINGLE.replace('exp /','exp *'),
                  DENSE.replace('peak = -float("inf")','peak = 0.0'), CAUSAL.replace('row + 1','row + 2'),
                  MULTI.replace('tl.where(col < n, p, 0.0)','p'),SINGLE.replace('axis=0','axis=1').replace('values, 0','values, 1')):
            self.path.write_text(s)
            self.assertGreater(prepare(self.path)['review_count'],0,s)

    def test_launch(self):
        fn,single = self.compile(MULTI),self.compile(SINGLE)
        x = torch.randn(5,33)
        y = torch.full_like(x,-1)
        lengths = torch.ones(5,dtype=torch.int32)
        with session('cpu'):
            for key,val in ((1,x),(2,None),(2,lengths.long()),(2,lengths[1:]),(3,32),(4,34),(5,32),(6,31)):
                args = [x,y,lengths,33,33,33,32]
                args[key]=val
                with self.assertRaises(Unsupported):
                    fn[(5,)](*args)
            for grid,block in [((5,),32),((4,),64),((5,2),64)]:
                with self.assertRaises(Unsupported):
                    single[grid](x,y,33,33,33,block)
            self.assertTrue((y==-1).all())
