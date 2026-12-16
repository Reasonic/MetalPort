from pathlib import Path
import tempfile
import unittest

import torch

from metalport.compat import transform
from metalport.runtime import session, Unsupported


SWAP="""import triton
import triton.language as tl
@triton.jit
def swap(a,b,pitch,n:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    a+=row*pitch
    b+=row*pitch
    col=tl.arange(0,B)
    valid=col<n
    x=tl.load(a+col,mask=valid,other=0)
    y=tl.load(a+n+col,mask=valid,other=0)
    tl.store(b+col,y,mask=valid)
    tl.store(b+n+col,x,mask=valid)
"""


def compile_swap(src):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'caller.py'
        p.write_text(src)
        code,events=transform(p)
        if any(e['kind']=='review' for e in events):
            return None
        scope={}
        exec(code,scope)
        return scope['swap']


class PackedRows(unittest.TestCase):
    def test_reject_syntax(self):
        self.assertTrue(compile_swap(SWAP))
        for old,new in [('a+n+col','a+B+col'),('b+n+col','b+col'),('a+n+col','a+n+n+col'),
                        ('b+n+col','b+pitch+col'),('a+n+col','a+col+n'),
                        ('a+col,mask','a+n+col,mask'),('n:tl.constexpr','n')]:
            self.assertIn(old,SWAP)
            self.assertIsNone(compile_swap(SWAP.replace(old,new)),new)

    def check(self,device):
        fn=compile_swap(SWAP)
        with session(device):
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                x=torch.arange(3*34).reshape(3,34).to(dtype)
                gold=torch.cat(x.chunk(2,dim=1)[::-1],dim=1)
                for offset in (0,3):
                    storage=torch.full((3,34+2*offset),-3,dtype=dtype,device=device)
                    src=storage[:,offset:offset+34]
                    src.copy_(x)
                    fn[(3,)](src,src,src.stride(0),17,32)
                    torch.testing.assert_close(src.cpu(),gold,rtol=0,atol=0)
                    if offset:
                        self.assertTrue((storage[:,:3]==-3).all() and (storage[:,-3:]==-3).all())
                arg=x.to(device)
                for stride,n,b,dst in [(34,17,16,arg),(17,17,32,arg),(34,16,32,arg),
                                        (34,17,32,arg.view_as(arg)),(34,17,32,arg[:,:17])]:
                    with self.assertRaises(Unsupported):
                        fn[(3,)](arg,dst,stride,n,b)
                    torch.testing.assert_close(arg.cpu(),x,rtol=0,atol=0)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        self.check('mps')
