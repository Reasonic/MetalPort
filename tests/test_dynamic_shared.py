import importlib.util
import unittest
import numpy as np
import torch
from metalport import cupy_ops as cp
from metalport.cuda_binding import resolve
from metalport.cuda_subset import lower, metal
from metalport.runtime import Unsupported, session
from validation.round63.fixtures import SOURCES, WRAPPER, POINT, DECL, CPP


@unittest.skipUnless(importlib.util.find_spec('pycparser'), 'optional CUDA parser')
class DynamicShared(unittest.TestCase):
    def test_lower(self):
        for name, source in SOURCES.items():
            plan=lower(source,name)
            self.assertTrue(plan.dynamic_shared)
            self.assertEqual(plan.tile,0)
            with self.assertRaises(ValueError):
                metal(plan)
        src=SOURCES['blocks']
        for old,new in [('extern __shared__','extern'), ('extern __shared__','__shared__'),
                        ('cache[]','cache[256]'), ('cache[]','cache[][2]'),
                        ('cache[]','cache[], other[]'), ('blockDim.x >> 1','128'),
                        ('cache[threadIdx.x]=','cache[i]='), ('__syncthreads();',''),
                        ('__syncthreads();','if(i<n)__syncthreads();'),
                        ('cache[]','cache[]; extern __shared__ float more[]')]:
            self.assertIn(old,src)
            self.assertIsNone(lower(src.replace(old,new),'blocks'),new)

    def test_bindings(self):
        for expr in ('threads*sizeof(float)','sizeof(float)*threads','256*sizeof(float)'):
            self.assertTrue(callable(resolve(DECL,WRAPPER.replace('threads*sizeof(float)',expr),
                                             'partial',{}).partial))
        self.assertTrue(callable(resolve(CPP,POINT,'contrast',{}).contrast))
        for old,new in [('threads*sizeof(float)','groups*sizeof(float)'),
                        ('threads*sizeof(float)','sizeof(double)*threads'),
                        ('threads*sizeof(float)','threads*4'), ('threads = 256','threads = 192'),
                        ('threads = 256','threads = 2048'), ('threads = 256','threads = 1'),
                        (',threads*sizeof(float)',''), ('sizeof(float)','sizeof(float),stream')]:
            self.assertIn(old,WRAPPER)
            with self.assertRaises(Unsupported):
                resolve(DECL,WRAPPER.replace(old,new),'partial',{})
        with self.assertRaises(Unsupported):
            resolve(CPP,POINT.replace('64*sizeof(float)','32*sizeof(float)'),'contrast',{})

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_rejection_and_reuse(self):
        with session('mps'):
            fn=cp.RawKernel(SOURCES['blocks'],'blocks')
            src=cp.ones(257,dtype=cp.float32)
            for b in (32,128,2,64,32):
                groups=256//b+1
                dst=cp.ones(groups+2,dtype=cp.float32)
                args=(src,dst[1:groups+1],np.int32(257))
                for bad in (0,b*4-1,b*4+4,-1,b*4.,True):
                    with self.assertRaises(Unsupported):
                        fn((groups,),(b,),args,shared_mem=bad)
                np.testing.assert_array_equal(dst.get(),np.ones(groups+2))
                fn((groups,),(b,),args,shared_mem=b*4)
                np.testing.assert_array_equal(dst.get(),[1]+[b]*(groups-1)+[1,1])
            for b in (1,3,33,192,1025):
                groups=256//b+1
                args=(src,cp.ones(groups,dtype=cp.float32),np.int32(257))
                with self.assertRaises(Unsupported):
                    fn((groups,),(b,),args,shared_mem=4*b)
