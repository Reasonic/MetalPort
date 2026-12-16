import importlib.util
import unittest
import numpy as np
import torch
from metalport.cuda_subset import lower
from metalport.runtime import session, Unsupported
from metalport import cupy_ops as cp
from validation.round58.fixtures import AFFINE,GATE


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA source parser')
class GridStride(unittest.TestCase):
    def test_reject_unproven_iteration(self):
        self.assertTrue(lower(AFFINE,'affine').grid_stride)
        self.assertTrue(lower(GATE,'gate').grid_stride)
        for src,dst in [('int i=','const int i='),('i<n','i<=n'),('i+=','n+='),
                        ('i+=','i-='),('gridDim.x','gridDim.y'),('gridDim.x','blockDim.x'),
                        ('gridDim.x','gridDim.x+1'),('x[i]','x[i+1]'),('out[i]','out[0]'),
                        ('float v','__syncthreads(); float v'),('x[i]*scale','x[i]*threadIdx.x'),
                        ('+threadIdx.x','+threadIdx.y'),('for(','out[0]=0.0f; for(')]:
            self.assertIsNone(lower(AFFINE.replace(src,dst),'affine'),dst)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_checked_geometry(self):
        with session('mps'):
            x=cp.ones(9,dtype=cp.float32)
            y=cp.ones(9,dtype=cp.float32)
            f=cp.RawKernel(AFFINE,'affine')
            for g,b,z,n in [(0,4,y,9),(2**31-4,1,y,9),(2,1025,y,9),(1,1,x,9),(1,4,y,8)]:
                with self.assertRaises(Unsupported):
                    f((g,),(b,),(x,z,np.float32(0),np.int32(n)))
            np.testing.assert_array_equal(y.get(),np.ones(9))
