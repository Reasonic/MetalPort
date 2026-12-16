import importlib.util
import unittest

import numpy as np
import torch

from metalport import cupy_ops as cp
from metalport.cuda_subset import lower,metal
from metalport.runtime import session,Unsupported
from validation.round79.fixtures import SOURCES


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class MultipleTiles(unittest.TestCase):
    def test_pointer_qualifiers(self):
        src=SOURCES['qualified']
        self.assertIsNotNone(lower(src,'qualified'))
        for old,new in [('__restrict__ a','__restrict__ __restrict__ a'),
                        ('__restrict__ b','const b'),('int n','int __restrict__ n'),
                        ('float* __restrict__ a','float __restrict__ *a')]:
            self.assertIsNone(lower(src.replace(old,new),'qualified'))

    def test_barrier(self):
        for k,(name,src) in enumerate(list(SOURCES.items())[:2],2):
            plan=lower(src,name)
            self.assertEqual(len(plan.extra_tiles),k-1)
            shader=metal(plan)
            self.assertEqual(shader.count('threadgroup float'),k)
            self.assertEqual(shader.count('threadgroup_barrier'),1)
            self.assertLess(shader.index('threadgroup_barrier'),shader.index('return;'))

    def test_reject_unverified_staging(self):
        src=SOURCES['neighbors']
        for old,new in [('y[64]','x[64]'),('y[64]','y[32]'),('y[64]','y[064]'),
                        ('float y','int y'),('float y','volatile float y'),
                        ('__shared__ float y[64]','extern __shared__ float y[]'),
                        ('y[lane]=','x[lane]='),('y[lane]=','y[lane+1]='),
                        ('a[i]','y[lane]'),('b[i]','x[lane]'),('-2.0f','b[i]'),
                        ('b[i]','b[i+1]'),('i<n ? b','i<=n ? b'),('i<n ? a','a'),
                        ('__syncthreads();',''),('__syncthreads();','if(i<n) __syncthreads();'),
                        ('(lane+1)%blockDim.x','lane+1'),('y[lane]=','__syncthreads(); y[lane]=')]:
            with self.subTest(new=new):
                self.assertIsNone(lower(src.replace(old,new),'neighbors'))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_unbounded_four(self):
        src='''extern "C" __global__ void gather4(const float* a,float* o){
            __shared__ float w[32]; __shared__ float x[32];
            __shared__ float y[32]; __shared__ float z[32];
            int l=threadIdx.x;
            int i=blockIdx.x*blockDim.x+l;
            x[l]=a[i]; z[l]=a[i]*2.0f; y[l]=a[i]*3.0f; w[l]=a[i]*4.0f;
            __syncthreads();
            o[i]=x[l]+y[blockDim.x-1-l]+z[(l+1)%blockDim.x]+w[l];
        }'''
        self.assertIsNone(lower(src.replace('int l=', '__shared__ float e[32]; int l='),'gather4'))
        with session('mps'):
            f=cp.RawKernel(src,'gather4')
            x=cp.arange(96,dtype=cp.float32)
            y=cp.zeros(96,dtype=cp.float32)
            f((3,),(32,),(x,y))
            a=np.arange(96,dtype=np.float32).reshape(3,32)
            np.testing.assert_array_equal(y.get(),(5*a+3*a[:,::-1]+2*np.roll(a,-1,axis=1)).flatten())
            for grid,block,dst in [(3,32,x),(6,16,y),(2,32,y)]:
                with self.assertRaises(Unsupported):
                    f((grid,),(block,),(x,dst))
