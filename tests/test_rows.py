from pathlib import Path
import tempfile
import unittest
import torch

from metalport.compat import transform
from metalport.runtime import session, Unsupported
from metalport.vector import next_power_of_2


SOURCE="""import triton
import triton.language as tl

@triton.jit
def clip(x,sx,y,sy,N:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(axis=0)
    x += row*sx
    y += row*sy
    col=tl.arange(0,B)
    mask=col<N
    val=tl.load(x+col,mask=mask,other=0)
    tmp=tl.minimum(val - -2.0,3.)
    tl.store(y+col,tmp+val,mask=mask)
"""


def compile_row(src):
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'kernel.py'
        path.write_text(src)
        code,events=transform(path)
        if any(e['kind']=='review' for e in events):
            return None
        scope={}
        exec(code,scope)
        return scope['clip']


class RowLaunch(unittest.TestCase):
    def test_reject_bad_source(self):
        self.assertTrue(compile_row(SOURCE))
        for old,new in [('axis=0','axis=1'),('row*sx','row*sx+1'),('row*sy','row*sy*2'),
                        ('x += row*sx','x += row*sx; x += row*sx'),('row*sy','row*y'),
                        ('x += row*sx',''),('col<N','col<=N'),('col<N','col<B'),
                        ('y+col','y+col+1'),('x+col','x+col-1'),('tmp+val','tl.sum(val,0)'),
                        ('x += row*sx','if N: x += row*sx'),('other=0','other=val')]:
            self.assertIn(old,SOURCE)
            self.assertIsNone(compile_row(SOURCE.replace(old,new)),new)
        self.assertEqual(next_power_of_2(257),512)
        for value in (-1,0,2**31,True):
            with self.assertRaises(Unsupported):
                next_power_of_2(value)

    def test_reject_before_write(self):
        fn=compile_row(SOURCE)
        with session('cpu'):
            x=torch.arange(15,dtype=torch.float32).reshape(3,5)
            y=torch.ones_like(x)
            for rows,sx,dst,sy,n,block,warps in [
                (2,5,y,5,5,8,4),(3,6,y,5,5,8,4),(3,5,y,4,5,8,4),(3,5,y,5,4,8,4),
                (3,5,y,5,5,4,4),(3,5,y,5,5,7,4),(3,5,y,5,5,8,3),(3,5,x,5,5,8,4),
                (3,5,y.half(),5,5,8,4),(3,5,y.expand(2,3,5),5,5,8,4)]:
                with self.assertRaises(Unsupported):
                    fn[(rows,)](x,sx,dst,sy,n,block,num_warps=warps)
            torch.testing.assert_close(x,torch.arange(15,dtype=torch.float32).view(3,5))
            torch.testing.assert_close(y,torch.ones_like(y))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_offset_and_padded_rows(self):
        fn=compile_row(SOURCE)
        alt=compile_row(SOURCE.replace('tmp+val','tl.abs(tmp)+val'))
        with session('mps') as calls:
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                a=torch.randn(7,23).to(dtype)
                x=a.to('mps')[:,2:19]
                data=a[:,2:19]
                ref=(data+2).clamp_max(3)
                buf=torch.full((7,21),-51.,device='mps',dtype=dtype)
                y=buf[:,1:18]
                fn[(7,)](x,23,y,21,N=17,B=32,num_warps=8)
                torch.testing.assert_close(y.cpu(),ref+data,atol=0,rtol=0)
                torch.testing.assert_close(buf[:,0].cpu(),torch.full((7,),-51.,dtype=dtype))
                torch.testing.assert_close(buf[:,18:].cpu(),torch.full((7,3),-51.,dtype=dtype))
                dense=torch.empty((7,17),device='mps',dtype=dtype)
                fn[lambda meta:(7,)](x,23,dense,17,17,32)
                torch.testing.assert_close(dense.cpu(),ref+data,atol=0,rtol=0)
                alt[(7,)](x,23,dense,17,17,32)
                torch.testing.assert_close(dense.cpu(),ref.abs()+data,atol=0,rtol=0)
            self.assertEqual(calls['triton.rows/metal'],3)
            self.assertEqual(calls['triton.rows/torch'],6)
