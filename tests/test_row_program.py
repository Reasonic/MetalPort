import ast
from pathlib import Path
import tempfile
import unittest

import torch

from metalport.compat import prepare,transform
from metalport.row_program import plan
from metalport.runtime import session,Unsupported


CODE="""import triton
import triton.language as tl

@triton.jit
def normalize(a, stride, b, pitch, n, B: tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    lane=tl.arange(0,B)
    energy=0.0
    for base in tl.range(0,n,B):
        idx=lane+base
        valid=idx<n
        x=tl.load(a+row*stride+idx,mask=valid,other=0.0)
        energy+=tl.sum(x*x,axis=0)
    scale=tl.sqrt(energy+0.25)
    for j in range(0,n,B):
        col=j+lane
        live=col<n
        y=tl.load(a+row*stride+col,mask=live,other=0.0)
        tl.store(b+row*pitch+col,y/scale,mask=live)
"""

GATHER="""import triton
import triton.language as tl

@triton.jit
def shift(a, stride, b, pitch, n, B: tl.constexpr):
    r=tl.program_id(0).to(tl.int64)
    x=tl.arange(0,B)
    mask=x<n
    v=tl.load(a+r*stride+x,mask=mask,other=0.0)
    best=tl.argmax(v,axis=0)
    at=tl.load(a+r*stride+best)
    tl.store(b+r*pitch+x,v-at,mask=mask)
"""


class CheckedRows(unittest.TestCase):
    def kernel(self,code=CODE,name='normalize'):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'novel.py'
            path.write_text(code)
            self.assertEqual(prepare(path)['review_count'],0)
            scope={}
            exec(transform(path)[0],scope)
            return scope[name]

    def test_unproved_sources(self):
        for old,new in [('stride+idx','pitch+idx'),('idx<n','idx<=n'),('j+lane','j+lane+1'),
                        ('a+row*stride+idx','b+row*pitch+idx'),('range(0,n,B)','range(1,n,B)'),
                        ('tl.sum(x*x,axis=0)','tl.sum(x*x,axis=1)'),('other=0.0','other=2.0'),
                        ('pitch+col','pitch+idx'),('live=col<n','live=col>n'),
                        ('energy=0.0','energy=arbitrary()'),('y/scale','y/x'),
                        ('row=tl','n=tl'),('tl.store','tl.atomic_add')]:
            self.assertIn(old,CODE)
            tree=ast.parse(CODE.replace(old,new))
            self.assertIsNone(plan(tree.body[-1],tree),new)

    def check(self,device):
        with session(device):
            fn=self.kernel()[(7,)]
            x=torch.arange(7*269,device=device,dtype=torch.float32).view(7,269)[:,3:260]
            buf=torch.full((7,271),-77.,device=device)
            out=buf[:,7:264]
            for b in (16,128,512):
                fn(x,269,out,271,257,b)
                ref=x.cpu().double()
                torch.testing.assert_close(out.cpu().double(),ref/(ref.square().sum(1,keepdim=True)+.25).sqrt(),
                                           atol=1e-7,rtol=1e-5)
            self.assertTrue((buf[:,:7]==-77).all() and (buf[:,264:]==-77).all())
            for bad in ((x,269,x,269,257,128),(x,270,out,271,257,128),(x,269,out,271,257,96)):
                with self.assertRaises(Unsupported):
                    fn(*bad)
            gather=self.kernel(GATHER,'shift')[(7,)]
            gather(x,269,out,271,257,512)
            torch.testing.assert_close(out,x-x.max(1,keepdim=True).values)
            # A padded zero wins over all negatives. The kernel must reject
            # the indirect read of that padded address before committing.
            prev=buf.clone()
            x.fill_(-1)
            with self.assertRaises(Unsupported):
                gather(x,269,out,271,257,512)
            self.assertTrue(torch.equal(buf,prev))

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_metal(self):
        self.check('mps')

    def test_checked_width_and_constant_indices(self):
        for device in ('cpu','mps'):
            if device=='mps' and not torch.backends.mps.is_available():
                continue
            with session(device):
                # Retain a real reduction while using an independently assigned
                # scalar address, including the first invalid column.
                for idx in ('0','12','n','14'):
                    code=GATHER.replace('best=tl.argmax(v,axis=0)',
                                        'largest=tl.max(v,axis=0)\n    best='+idx)
                    fn=self.kernel(code,'shift')[(2,)]
                    x=torch.arange(26,device=device,dtype=torch.float32).reshape(2,13)
                    out=torch.full_like(x,-98.)
                    if idx in ('0','12'):
                        fn(x,13,out,13,13,16)
                        self.assertTrue(torch.equal(out,x-x[:,int(idx):int(idx)+1]))
                    else:
                        with self.assertRaises(Unsupported):
                            fn(x,13,out,13,13,16)
                        self.assertTrue((out==-98).all().item())

    def test_reduced_precision_requires_each_load_cast(self):
        src=CODE.replace('other=0.0)','other=0.0).to(tl.float32)')
        for device in ('cpu','mps'):
            if device=='mps' and not torch.backends.mps.is_available():
                continue
            with session(device):
                for dtype in (torch.float16,torch.bfloat16):
                    x=torch.arange(258,device=device,dtype=dtype).reshape(2,129)
                    out=torch.full((2,129),-1.,device=device)
                    for code in (CODE,CODE.replace('other=0.0)','other=0.0).to(tl.float32)',1)):
                        with self.assertRaises(Unsupported):
                            self.kernel(code)[(2,)](x,129,out,129,129,64)
                        self.assertTrue((out==-1).all())
                    self.kernel(src)[(2,)](x,129,out,129,129,64)
                    ref=x.cpu().float()
                    torch.testing.assert_close(out.cpu(),ref/(ref.square().sum(1,keepdim=True)+.25).sqrt())
