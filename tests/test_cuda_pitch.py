import importlib.util
import unittest
import numpy as np
import torch

from metalport import cupy_ops as cp
from metalport.cuda_subset import lower,metal
from metalport.runtime import Unsupported,session
from validation.round70.fixtures import BLEND,SWAP,PACK


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class Pitch(unittest.TestCase):
    def test_address_proof(self):
        p=lower(BLEND,'blend')
        self.assertEqual(p.args[-5:],('height','width','pitch','pitch','pitch'))
        self.assertEqual(p.layouts[:3],(('i',6),('i',7),('i',8)))
        self.assertIn('p.y*uint(a8)+p.x',metal(p))
        self.assertIn('p.x*uint(a3)+p.y',metal(lower(SWAP,'swap2')))
        self.assertEqual(lower(PACK,'pack').layouts[:2],(('i',3),'i'))
        one=BLEND.replace(',int ys,int os','').replace('v*ys','v*xs').replace('v*os','v*xs')
        self.assertEqual(lower(one,'blend').layouts[:3],(('i',6),)*3)

    def test_reject_unproven(self):
        for old,new in [('xs*v+u','v*cols+u'),('xs*v+u','xs*v+v'),('xs*v+u','u*xs+v+1'),
                        ('v*os+u','v*os+v'),('v*os+u','v*os'),('v*os+u','v*os+u%cols'),
                        ('x[i]','x[i]+x[u]'),('v*ys','v*xs'),('v<rows','v<=rows'),
                        ('int ys','float ys'),('int os','int rows'),('v<rows','u<rows'),
                        ('int os','int os,int spare'),('x[i]','x[i+1]')]:
            with self.subTest(case=new):
                self.assertIn(old,BLEND)
                self.assertIsNone(lower(BLEND.replace(old,new),'blend'))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_padding_and_offsets(self):
        with session('mps') as counts:
            fn=cp.RawKernel(SWAP,'swap2')
            for h,w,p,q in [(1,1,1,1),(3,7,11,5),(17,9,9,29),(9,17,32,9)]:
                for offset in (0,3):
                    src=np.arange(h*p,dtype=np.float32).reshape(h,p)
                    src[:,w:]=np.nan
                    ref=np.arange(w*q+offset+2,dtype=np.float32)*-1
                    ref[offset:offset+w*q].reshape(w,q)[:,h:]=np.nan
                    x=cp.asarray(src)
                    bias=cp.arange(w,dtype=cp.float32)
                    y=cp.asarray(ref.copy())
                    dst=y[offset:offset+w*q]
                    fn(((w+7)//8,(h+3)//4),(8,4),(dst,x,bias,*map(np.int32,(q,h,w,p))))
                    ref[offset:offset+w*q].reshape(w,q)[:,:h]=(src[:,:w]+np.arange(w)).T
                    np.testing.assert_array_equal(y.get().view(np.uint32),ref.view(np.uint32))
                    np.testing.assert_array_equal(x.get(),src)
            self.assertEqual(counts['cuda_subset/pitched'],8)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_no_write_on_error(self):
        with session('mps') as counts:
            fn=cp.RawKernel(SWAP,'swap2')
            a=cp.ones(55,dtype=cp.float32)
            b=cp.ones(7,dtype=cp.float32)
            out=cp.ones(63,dtype=cp.float32)
            args=(out,a,b,*map(np.int32,(9,5,7,11)))
            for slot,bad in [(0,out[:62]),(0,out[:35]),(1,a[:35]),(1,out[:55]),(2,b[:6]),
                             (3,np.int32(4)),(3,np.int32(8)),(3,np.int32(2**30)),(6,11),
                             (6,np.int32(-11)),(6,np.int32(6)),(6,np.int32(44)),(6,np.int64(11)),
                             (6,np.int32(2**31-1)),(4,np.int32(6)),(5,np.int32(0))]:
                with self.subTest(slot=slot),self.assertRaises(Unsupported):
                    fn((2,3),(4,2),args[:slot]+(bad,)+args[slot+1:])
            self.assertEqual(counts['cuda_subset/pitched'],0)
            np.testing.assert_array_equal(out.get(),np.ones(63))
