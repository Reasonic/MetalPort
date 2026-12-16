from pathlib import Path
import tempfile
import unittest
import torch
from metalport.compat import transform
from metalport.runtime import Unsupported, session


PROGRAM="""import triton
import triton.language as tl

@triton.jit
def choose(x,y,n,B:tl.constexpr, CLAMP:tl.constexpr,NEG:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    m=i<n
    v=tl.load(x+i,mask=m,other=0.)
    if CLAMP:
        t=tl.maximum(v,0.)
    else:
        t=v*v
    if NEG:
        u=-t
    else:
        u=t+1.
    tl.store(y+i,u,mask=m)
"""


def compile_kernel(source):
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)/'kernel.py'
        p.write_text(source)
        scope={}
        exec(transform(p)[0],scope)
        return scope['choose']


class Specialization(unittest.TestCase):
    def test_variants(self):
        fn=compile_kernel(PROGRAM)
        for device in ['cpu']+(['mps'] if torch.backends.mps.is_available() else []):
            with session(device):
                x=torch.arange(-15,18,device=device).float()
                for a in (False,True):
                    for b in (False,True):
                        y=torch.empty_like(x)
                        fn[(2,)](x,y,33,32,a,NEG=b)
                        t=x.clamp_min(0) if a else x.square()
                        torch.testing.assert_close(y,-t if b else t+1)

    def test_invalid_branch(self):
        with session('cpu'):
            x=torch.ones(17)
            y=torch.zeros_like(x)
            for invalid in ('tl.load(x+i+1,mask=m)','tl.cast(x,tl.int64)','tl.unknown(v)'):
                fn=compile_kernel(PROGRAM.replace('tl.maximum(v,0.)',invalid))
                for flag in (2,1,True,-1,0.):
                    with self.assertRaises(Unsupported):
                        fn[(1,)](x,y,17,32,flag,False)
                self.assertTrue(torch.equal(y,torch.zeros_like(y)))
                fn[(1,)](x,y,17,32,False,True)
                self.assertTrue(torch.equal(y,-x))
                y.zero_()
