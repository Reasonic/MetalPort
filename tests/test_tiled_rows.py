from pathlib import Path
import tempfile
import unittest

import torch

from metalport.compat import transform
from metalport.runtime import Unsupported,session

KERNEL="""import triton
import triton.language as tl
@triton.jit
def gate(v):
    return v * tl.sigmoid(v)

@triton.jit
def update(x,y,pitch,gain,n,B:tl.constexpr):
    r=tl.program_id(axis=0)
    p=tl.program_id(axis=1)
    x += r*pitch
    y += r*pitch
    col=p*B+tl.arange(0,B)
    valid=col<n
    a=tl.load(x+col,mask=valid,other=0)
    b=tl.load(y+col,mask=valid,other=0)
    z=gate(a.to(tl.float32)*gain.to(tl.float32)).cast(b.dtype)
    tl.store(x+col,b,mask=valid)
    tl.store(y+col,z+a,mask=valid)
"""


def compile_example(src):
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)/'input.py'
        p.write_text(src)
        code,events=transform(p)
        if any(e['kind']=='review' for e in events):
            return None
        scope={}
        exec(code,scope)
        return scope


class TiledRows(unittest.TestCase):
    def test_guards(self):
        self.assertTrue(compile_example(KERNEL))
        for a,b in [('axis=1','axis=0'),('axis=1','axis=2'),('r*pitch','p*pitch'),
                    ('p*B','r*B'),('col<n','col<=n'),('col<n','tl.arange(0,B)<n'),
                    ('x+col','x+tl.arange(0,B)'),('z+a','z+a+col'),('v * tl.sigmoid(v)','v + tl.sigmoid(v)'),
                    ('gain.to(tl.float32)','pitch.to(tl.float32)'),('y+col,z+a','x+col,z+a'),
                    ('gain.to(tl.float32)','gain.to(tl.float16)')]:
            with self.subTest(a=a,b=b):
                self.assertIsNone(compile_example(KERNEL.replace(a,b)))
        with self.assertRaises(Unsupported):
            compile_example(KERNEL)['gate'](1.)

    def test_before_mutation(self):
        fn=compile_example(KERNEL)['update']
        with session('cpu'):
            x=torch.arange(34,dtype=torch.float32).reshape(2,17)
            y=-x
            for g,scale,other in [((2,),1.,y),((2,2),1.,y),((2,4),1.,y),((2,3),float('inf'),y),
                                  ((2,3),float('nan'),y),((2,3),True,y),((2,3),1.,x)]:
                with self.assertRaises(Unsupported):
                    fn[g](x,other,17,scale,17,8)
            torch.testing.assert_close(x,torch.arange(34,dtype=torch.float32).reshape(2,17))
            torch.testing.assert_close(y,-x)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_swap_and_tail(self):
        fn=compile_example(KERNEL)['update']
        with session('mps'):
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                a=torch.linspace(-1,1,51).reshape(3,17).to(dtype)
                b=a.neg()
                left=torch.full((3,23),-42.,dtype=dtype,device='mps')
                right=left.clone()
                x,y=left[:,3:20],right[:,3:20]
                x.copy_(a)
                y.copy_(b)
                fn[(3,3)](x,y,23,-.75,17,8)
                z=a.float()*(-.75)
                ref=(z*z.sigmoid()).to(dtype)+a
                torch.testing.assert_close(x.cpu(),b,rtol=0,atol=0)
                torch.testing.assert_close(y.cpu(),ref)
                for t in (left,right):
                    self.assertTrue((t[:,:3]==-42).all() and (t[:,20:]==-42).all())
