"""Memory ownership and bounded native-source replacement tests."""
import gc
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from metalport import cupy_ops as cp
from metalport.compat import prepare, transform
from metalport.runtime import session, Unsupported
from validation.round26.fixtures import BOUNDED


class Arrays(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'op.py'
        self.path.write_text(BOUNDED)
        scope={}
        exec(transform(self.path)[0],scope)
        self.fn=scope['product']

    def check(self,device):
        with session('cpu'):
            foreign=cp.ones(4,dtype=cp.float32)
        with session(device) as counts:
            host=np.arange(48,dtype=np.float32).reshape(6,8)
            a=cp.asarray(host)
            self.assertEqual(a.device.type,device)
            self.assertIs(cp.asarray(a,copy=False),a)
            host[0,0]=-1
            self.assertEqual(a[0,0].get().item(),0)
            view=a[1::2,1::2]
            self.assertEqual(view.strides,(64,8))
            clone=cp.array(view)
            view[0,0]=87
            self.assertEqual(clone[0,0].get().item(),9)
            self.assertEqual(a[1,1].get().item(),87)
            self.assertEqual(a.T[1,1].get().item(),87)
            del a
            gc.collect()
            np.testing.assert_array_equal(view.get(),np.array([[87,11,13,15],[25,27,29,31],[41,43,45,47]]))
            downloaded=cp.asnumpy(view)
            downloaded[:]=0
            self.assertEqual(view[0,0].get().item(),87)
            x=cp.arange(11,dtype=cp.float32)
            x[1:]=x[:-1]
            np.testing.assert_array_equal(x.get(),np.r_[0,np.arange(10)])
            if device=='mps':
                with self.assertRaises(Unsupported):
                    cp.asarray(foreign)
            for n in (1,31,32,33,4097):
                src=cp.arange(n,dtype=cp.float32)
                dst=cp.ones(n+2,dtype=cp.float32)
                self.fn(((n+31)//32,),(32,),(src,src,dst[1:-1],np.int32(n)))
                self.assertEqual(dst.device.type,device)
                np.testing.assert_array_equal(dst.get(),np.r_[1,np.arange(n,dtype=np.float32)**2,1])
            self.assertEqual(counts['cupy.pointwise/torch'],5)
        with self.assertRaises(Unsupported):
            x.get()

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'requires MPS')
    def test_mps(self):
        self.check('mps')

    def test_invalid(self):
        with session('cpu'):
            x=cp.arange(65,dtype=cp.float32)
            out=cp.ones(65,dtype=cp.float32)
            for grid,arg,val in [((1,),np.int32(65),out),((3,),65,out),((3,),np.int32(64),out),
                                 ((3,),np.int32(65),x),((3,),np.int32(65),out[::2])]:
                with self.assertRaises(Unsupported):
                    self.fn(grid,(32,),(x,x,val,arg))
            with self.assertRaises(Unsupported):
                self.fn((3,),(32,),(x,x,out,np.int32(65)),stream=1)
            np.testing.assert_array_equal(out.get(),np.ones(65))
            np.testing.assert_array_equal(x.get(),np.arange(65))
            with self.assertRaises(Unsupported):
                cp.asarray(np.ones(5,dtype=np.float64))
            with self.assertRaises(ValueError):
                cp.asarray(np.ones(5,dtype=np.float32),copy=False)
            with self.assertRaises(Unsupported):
                x[::-1]
            with self.assertRaises(Unsupported):
                np.asarray(x)

    def test_review(self):
        for src in (BOUNDED.replace('a[i]','a[i+1]'),BOUNDED.replace('i < count','i <= count'),
                    BOUNDED.replace('out[i]','a[i]'),BOUNDED.replace('blockIdx.x','blockIdx.y'),
                    BOUNDED.replace('arrays.RawKernel','arrays.RawModule'),BOUNDED+'arrays.cuda.Device(1)\n'):
            self.path.write_text(src)
            self.assertGreater(prepare(self.path)['review_count'],0)
        self.path.write_text("try:\n import cupy as cp\nexcept ImportError:\n cp=None\n")
        self.assertNotIn('metalport.cupy_ops',transform(self.path)[0].co_names)
