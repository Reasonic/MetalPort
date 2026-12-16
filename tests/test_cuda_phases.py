import importlib.util
import unittest

import numpy as np
import torch

from metalport import cupy_ops as cp
from metalport.cuda_subset import lower,metal
from metalport.runtime import session,Unsupported
from validation.round85.fixtures import SOURCES


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class SharedPhases(unittest.TestCase):
    def test_uniform_before_tail_exit(self):
        for name,count in [('cascade',2),('pingpong',3)]:
            plan=lower(SOURCES[name],name)
            shader=metal(plan)
            self.assertEqual(len(plan.updates),count-1)
            self.assertEqual(shader.count('threadgroup_barrier'),count)
            self.assertLess(shader.rindex('threadgroup_barrier'),shader.index('return;'))

    def test_fail_closed(self):
        for old,new in [
            ('a[i]-b[i]','a[i]-y[lane]'),
            ('y[lane]=x','x[lane]=x'),
            ('y[lane]=x','y[lane+1]=x'),
            ('+x[lane]','+b[i]'),
            ('+x[lane]','+y[lane]'),
            ('+x[lane]','+x[lane+1]'),
            ('y[lane]=x','if(i<n) y[lane]=x'),
            ('y[lane]=x','y[lane]=x[lane]; y[lane]=x'),
            ('__syncthreads();',''),
            ('__syncthreads();','if(i<n) __syncthreads();'),
            ('__syncthreads();','__syncthreads(1);'),
            ('__syncthreads();','return; __syncthreads();'),
        ]:
            src=SOURCES['cascade']
            self.assertIn(old,src)
            self.assertIsNone(lower(src.replace(old,new,1),'cascade'),new)
        first,second=SOURCES['cascade'].rsplit('__syncthreads();',1)
        self.assertIsNone(lower(first+second,'cascade'))

    def test_late_hazards(self):
        src=SOURCES['pingpong']
        for old,new in [('v[lane]=y','v[lane]=x'),('y[lane]-y','v[lane]-y'),
                        ('v[lane]=y','x[lane]=y'),('v[lane]=y','v[lane]=a[i]+y')]:
            self.assertIsNone(lower(src.replace(old,new),'pingpong'),new)
        src=SOURCES['cascade']
        more='x[lane]=y[lane]; __syncthreads(); y[lane]=x[lane]; __syncthreads(); '
        self.assertIsNotNone(lower(src.replace('if(i<n)',3*more+'if(i<n)'),'cascade'))
        self.assertIsNone(lower(src.replace('if(i<n)',4*more+'if(i<n)'),'cascade'))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_unbounded_and_bad_launch(self):
        text=SOURCES['cascade'].replace(', int n','').replace('i<n ? a[i]-b[i] : -1.0f','a[i]-b[i]')
        text=text.replace('if(i<n) ','')
        with session('mps'):
            f=cp.RawKernel(text,'cascade')
            x=cp.arange(128,dtype=cp.float32)
            y=cp.ones(128,dtype=cp.float32)
            z=cp.zeros(128,dtype=cp.float32)
            f((2,),(64,),(x,y,z))
            a=np.arange(128,dtype=np.float32).reshape(-1,64)-1
            ref=((np.roll(a,-1,1)+a)[:,::-1]-a).flatten()
            np.testing.assert_array_equal(z.get(),ref)
            for grid,block,out in [(2,32,z),(1,64,z),(2,64,x)]:
                with self.assertRaises(Unsupported):
                    f((grid,),(block,),(x,y,out))
            np.testing.assert_array_equal(z.get(),ref)
