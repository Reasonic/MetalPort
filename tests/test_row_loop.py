import tempfile
from pathlib import Path
import unittest

import torch
from metalport.compat import prepare,transform
from metalport.runtime import session,Unsupported


CODE='''import triton
import triton.language as tl

@triton.jit
def step(a,p,y,q,width,B:tl.constexpr,linear:tl.constexpr=True):
    r=tl.program_id(0)
    a+=r*p
    y+=r*q
    for j in range(0,width,B):
        col=j+tl.arange(0,B)
        live=col<width
        v=tl.load(a+col,mask=live,other=0).to(tl.float32)
        if linear:
            h=v+0.25
        else:
            h=tl.sigmoid(v)
        tl.store(y+col,h,mask=live)
'''


class RowLoop(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path=Path(folder.name)/'kernel.py'

    def kernel(self,code=CODE):
        self.path.write_text(code)
        self.assertEqual(prepare(self.path)['review_count'],0)
        scope={}
        exec(transform(self.path)[0],scope)
        return scope['step']

    def test_flags_and_tails(self):
        with session('cpu'):
            launch=self.kernel()
            x=torch.arange(33.).view(3,11)[:,:9]
            out=torch.empty_like(x)
            launch[(3,)](x,11,out,9,9,4)
            torch.testing.assert_close(out,x+.25)
            launch[lambda m:(3,) if not m['linear'] else (1,)](x,11,out,9,9,4,False)
            torch.testing.assert_close(out,x.sigmoid())
            invert=self.kernel(CODE.replace('if linear:', 'if not linear:').replace('=True',''))
            invert[(3,)](x,11,out,9,9,4,linear=False)
            torch.testing.assert_close(out,x+.25)

    def test_rejected_launch(self):
        with session('cpu'):
            launch=self.kernel()
            x=torch.arange(30.).view(3,10)
            out=torch.full_like(x,-5.)
            for grid,p,y,b,flag in [((2,),10,out,4,False),((3,),10,x,4,False),((3,),9,out,4,False),
                                    ((3,3),10,out,4,False),((3,),10,out,3,True),((3,),10,out,4,1)]:
                with self.assertRaises(Unsupported):
                    launch[grid](x,p,y,10,10,b,flag)
                self.assertTrue((out==-5.).all())
                self.assertTrue(torch.equal(x,torch.arange(30.).view(3,10)))

    def test_unproved_loop(self):
        for old,new in [('range(0','range(1'),('width,B):','p,B):'),('width,B):','width,1):'),
                        ('col=j+', 'col=1+'),('live=col<width','live=col<=width'),('if linear:', 'if v:'),
                        ('h=v+0.25','h=h+v'),('h=v+0.25','h=v+j'),('h=v+0.25','h=v+linear'),
                        ('h=tl.sigmoid','z=tl.sigmoid'),('h=v+0.25','h=tl.sum(v,axis=0)'),
                        ('y+col','y+col+1'),('=True','=1'),('v=tl.load','v=v+tl.load'),
                        ('@triton.jit','range=other\n@triton.jit'),('a+=r*p','a+=r*q'),
                        ('tl.store(y+col,h,mask=live)','tl.store(y+col,h,mask=live)\n    else:\n        pass')]:
            with self.subTest(new=new):
                self.assertIn(old,CODE)
                self.path.write_text(CODE.replace(old,new))
                self.assertGreater(prepare(self.path)['review_count'],0)

    def test_exp_requires_promotion(self):
        from metalport.row_fusion import packed_shader
        layout=(('a',0,False),('y',1,False))
        for op in ('exp','neg'):
            for dtype in (torch.float16,torch.bfloat16):
                steps=(('load','a',0),(op,('tensor',0)))
                self.assertIsNone(packed_shader(dtype,layout,steps,(('y',1,False),)))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS')
    def test_exp_and_negation_on_pitched_rows(self):
        code=CODE.replace('h=v+0.25','h=-tl.exp(v)').replace('h=tl.sigmoid(v)','h=-v')
        with session('mps'):
            fn=self.kernel(code)
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                a=torch.linspace(-7.,2.,87).to(dtype).reshape(3,29)
                x=a.to('mps')[:,2:25]
                y=torch.full((3,33),10.,dtype=dtype,device='mps')
                for flag in (True,False):
                    fn[(3,)](x,29,y[:,3:26],33,23,8,flag)
                    v=a[:,2:25].float()
                    ref=-(v.exp() if flag else v)
                    torch.testing.assert_close(y[:,3:26].cpu(),ref.to(dtype))
                    self.assertTrue((y[:,:3]==10.).all() and (y[:,26:]==10.).all())
                self.assertTrue(torch.equal(x.cpu(),a[:,2:25]))
