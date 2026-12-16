import unittest
import importlib.util
import numpy as np
import torch
from metalport import cupy_ops as cp
from metalport.runtime import session, Unsupported
from metalport.cuda_subset import lower,metal
from validation.round31.fixtures import POINT,REVERSE,NEIGHBOR


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA source parser')
class Lower(unittest.TestCase):
    def test_ir(self):
        p=lower(POINT,'combine')
        self.assertEqual(p,lower(POINT.replace('combine','other'),'other'))
        self.assertNotIn('combine',metal(p))
        self.assertIn('threadgroup_barrier',metal(lower(NEIGHBOR,'neighbor')))
        for old,new in [('__syncthreads();',''),('buf[64]','buf[0]'),('buf[64]','buf[1025]'),
                        ('__syncthreads();','if(index<4) __syncthreads();'),
                        ('buf[threadIdx.x]','buf[threadIdx.y]'),('out[index]','out[index+1]'),
                        ('blockDim.x-1','blockDim.x+1'),('const float','float'),
                        ('x[index]','x[0]'),('threadIdx.x;','threadIdx.x; return;'),
                        ('void','int'),('float *x','float * const x'),('buf[64]','buf[063]')]:
            self.assertIsNone(lower(REVERSE.replace(old,new),'reverse'),old)
        for src in (POINT+'#',POINT.replace('i<n','i<=n'),POINT.replace('scale+','scale/'),
                    POINT.replace('b[i]','b[i-1]'),POINT.replace('0.125f','0.125'),POINT+'void q(){}'):
            self.assertIsNone(lower(src,'combine'))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps(self):
        with session('mps') as counts:
            x=cp.arange(256,dtype=cp.float32)
            y=cp.ones(258,dtype=cp.float32)
            out=y[1:257]
            fn=cp.RawKernel(REVERSE,'reverse')
            fn((4,),(64,),(x,out))
            expected=-np.arange(256,dtype=np.float32).reshape(-1,64)[:,::-1].flatten()
            np.testing.assert_array_equal(y.get(),np.r_[1,expected,1])
            for grid,block,args in [(4,32,(x,out)),(3,64,(x,out)),(4,64,(x,x)),
                                    (4,64,(x,out[::2])),(2,128,(x,out))]:
                with self.assertRaises(Unsupported):
                    fn((grid,),(block,),args)
            fn=cp.RawKernel(POINT,'combine')
            for scale,n in [(1.,np.int32(256)),(np.float32(1),256),(np.float32(1),np.int32(255))]:
                with self.assertRaises(Unsupported):
                    fn((4,),(64,),(x,scale,x,out,n))
            np.testing.assert_array_equal(y.get(),np.r_[1,expected,1])
            self.assertEqual(counts['cuda_subset/metal'],1)
