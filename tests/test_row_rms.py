import ast
import unittest

import torch

from metalport.rms_plan import plan
from metalport.row_rms import RowRMS
from metalport.runtime import Unsupported,session

# Different parameter order, reordered pointer advances and an inline reduction.
SOURCE='''
def compute(src,weight,target,stats,cols:tl.constexpr,eps:tl.constexpr,B:tl.constexpr,
            pitch:tl.constexpr,out_pitch:tl.constexpr,step:tl.constexpr):
    row=tl.program_id(0)
    idx=tl.arange(0,B)
    valid=idx<cols
    src+=row*pitch
    stats+=row*step
    target+=row*out_pitch
    gain=tl.load(weight+idx,other=0.,mask=valid)
    vals=tl.load(src+idx,other=0.,mask=valid).to(tl.float32)
    e=tl.full((),eps,tl.float32)
    factor=tl.math.rsqrt(e+tl.sum(vals*vals,axis=0)/cols)
    tl.store(stats,factor)
    tmp=(factor*vals).to(gain.dtype)
    tl.store(target+idx,gain*tmp,mask=valid)
'''


def parse(source):
    return plan(ast.parse(source).body[0])


class RmsRows(unittest.TestCase):
    def test_reject_malformed(self):
        self.assertIsNotNone(parse(SOURCE))
        for old,new in [('idx<cols','idx<=cols'),('row*pitch','row*out_pitch'),('row*step','row+step'),
                        ('0.,mask','1.,mask'),('tl.float32','tl.float16'),('axis=0','axis=1'),
                        ('/cols','/B'),('factor*vals','factor+vals'),('tmp,mask=valid','tmp'),
                        ('stats,factor','stats,vals'),('weight+idx','weight+idx+1'),
                        ('gain*tmp','gain+tmp'),('tmp=(factor*vals).to(gain.dtype)','tmp=factor*vals'),
                        ('tl.store(stats,factor)','tl.store(stats,factor)\n    tl.store(stats,factor)'),
                        ('idx=tl.arange','row=tl.program_id(0)\n    idx=tl.arange'),
                        ('other=0.,mask=valid','mask=valid'),('row=tl.program_id(0)','row=tl.program_id(1)')]:
            with self.subTest(old=old,new=new):
                self.assertIn(old,SOURCE)
                self.assertIsNone(parse(SOURCE.replace(old,new)))

    def test_fail_before_writes(self):
        with session('cpu'):
            kernel=RowRMS(parse(SOURCE))
            x=torch.arange(15,dtype=torch.float32).view(3,5)
            w=torch.ones(5)
            y=torch.full_like(x,-9)
            stats=torch.full((3,),-7.)
            args=(x,w,y,stats,5,1.e-6,8,5,5,1)
            for slot,bad in [(1,w.half()),(1,x[0]),(2,x),(3,stats.half()),(3,stats[:2]),
                             (4,4),(4,True),(5,-1.),(5,0.),(5,float('nan')),(5,float('inf')),
                             (6,4),(6,7),(6,2**17),(7,4),(8,6),(9,2)]:
                with self.subTest(slot=slot),self.assertRaises(Unsupported):
                    kernel[(3,)](*args[:slot],bad,*args[slot+1:])
            for g in [(2,),(3,1),(3.,),()]:
                with self.assertRaises(Unsupported):
                    kernel[g](*args)
            with self.assertRaises(Unsupported):
                kernel[(3,)](*args,num_warps=3)
            self.assertTrue((stats==-7).all() and (y==-9).all())

    def check(self,device):
        with session(device) as counts:
            kernel=RowRMS(parse(SOURCE))
            for dtype in (torch.float16,torch.bfloat16,torch.float32):
                for pad in (0,3):
                    host=torch.linspace(-3,3,5*(11+pad)).reshape(5,-1).to(dtype)
                    w=torch.linspace(.1,2,11).to(dtype)
                    x=host.to(device)[:,:11]
                    y=torch.full_like(host,-99,device=device)
                    r=torch.empty(5,device=device)
                    kernel[lambda meta:(meta['src'].size(0),)](
                        x,w.to(device),y[:,:11],r,11,1.e-6,16,11+pad,11+pad,1)
                    v=host[:,:11].float()
                    inv=torch.rsqrt(v.square().mean(1)+1.e-6)
                    ref=(v*inv[:,None]).to(dtype)*w
                    torch.testing.assert_close(y[:,:11].cpu(),ref,rtol=.01 if dtype!=torch.float32 else 1e-5,atol=1.e-6)
                    torch.testing.assert_close(r.cpu(),inv)
                    self.assertTrue((y[:,11:]==-99).all())
            self.assertEqual(counts['triton.rms/torch'],3 if device=='mps' else 6)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        self.check('mps')
