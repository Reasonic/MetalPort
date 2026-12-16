import tempfile
from pathlib import Path
import unittest
import torch
import metalport
from metalport.compat import transform,prepare

SRC="""import triton
import triton.language as tl
@triton.jit
def f(x,y,n,D:tl.constexpr):
    lane=tl.program_id(0)*D+tl.arange(0,D)
    m=lane<n
    a=tl.load(x+lane,mask=m)
    b=tl.sin(a)*tl.cos(a)+tl.sqrt(tl.abs(a))
    tl.store(y+lane,b,mask=m)
"""


class VectorMath(unittest.TestCase):
    def test_signature(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'op.py'
            path.write_text(SRC)
            self.assertFalse(prepare(path)['review_count'])
            for expr in ('tl.sin(a, a)','tl.sin(a,fast=True)','tl.sin(n)','other.sin(a)','tl.sinh(a)'):
                path.write_text(SRC.replace('tl.sin(a)',expr))
                self.assertTrue(prepare(path)['review_count'])

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_mask_and_offsets(self):
        with tempfile.TemporaryDirectory() as folder,metalport.enable('mps') as ctx:
            path=Path(folder)/'op.py'
            path.write_text(SRC)
            env={}
            exec(transform(path)[0],env)
            x=torch.linspace(-3.,3.,139,device='mps')[3:-5]
            y=torch.full((145,),-21.,device='mps')
            env['f'][(2,)](x,y[6:-8],131,128)
            self.assertTrue((y[:6]==-21).all() and (y[-8:]==-21).all())
            a=x.cpu().double()
            torch.testing.assert_close(y[6:-8].cpu().double(),a.sin()*a.cos()+a.abs().sqrt(),atol=1e-6,rtol=1e-6)
            self.assertEqual(ctx.counts['triton.pointwise/metal'],1)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_domain_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as folder,metalport.enable('mps'):
            path=Path(folder)/'op.py'
            x=torch.tensor([float('-inf'),-1.,0.,1.,float('inf'),float('nan')],device='mps')
            for op in ['log','exp','sqrt','sin','cos','abs']:
                path.write_text(SRC.replace('tl.sin(a)*tl.cos(a)+tl.sqrt(tl.abs(a))',
                                            f'tl.{op}(a)*1.0+0.0+0.0+0.0'))
                env={}
                exec(transform(path)[0],env)
                y=torch.empty_like(x)
                env['f'][(1,)](x,y,6,32)
                torch.testing.assert_close(y.cpu(),getattr(torch,op)(x.cpu()),equal_nan=True,msg=op)
