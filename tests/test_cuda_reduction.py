import importlib.util
import unittest

import numpy as np
import torch

from metalport import cupy_ops as cp
from metalport.cuda_binding import resolve
from metalport.cuda_subset import lower, metal
from metalport.runtime import Unsupported, session
from validation.round33.fixtures import ONE, UNARY
from validation.round46.fixtures import DOT, ENERGY, MAX, MIN, SUM


@unittest.skipUnless(importlib.util.find_spec('pycparser'), 'optional CUDA source parser')
class Reduction(unittest.TestCase):
    def test_tree_contract(self):
        for source, name, op in [(SUM,'blocks','sum'), (DOT,'dotpair','sum'), (MAX,'peak','max'),
                                 (MIN,'low','min'), (ENERGY,'energy','sum')]:
            plan = lower(source, name)
            self.assertEqual(plan.reduction, op)
            code = metal(plan)
            self.assertEqual(code.count('threadgroup_barrier'), 2)
            self.assertNotIn('return;', code)
        for old, new in [
            ('[256]', '[192]'), ('[256]', '[1]'), ('i<n ?', 'i<=n ?'), ('0.0f','src[i]'),
            ('__syncthreads();\n    for','for'), ('__syncthreads();\n    }','}'),
            ('__syncthreads();','if(i<n)__syncthreads();'), ('for(', 'if(i>=n)return;for('),
            ('blockDim.x >> 1', 'blockDim.x >> 2'), ('blockDim.x >> 1', '64'),
            ('s>0','s>=0'), ('s>>=1','s>>=2'), ('s>>=1','s--'), ('int s=', 'const int s='),
            ('threadIdx.x<s','threadIdx.x<=s'), ('x]+=','x+s]+='), ('+=','-='),
            ('x+s]', 'x+1]'), ('x+s]', 'x-s]'), ('x==0', 'x==1'), ('cache[0]', 'cache[1]'),
            ('out[blockIdx.x]', 'out[i]'), ('out[blockIdx.x]', 'out[threadIdx.x]'),
            ('=cache[0];', '+=cache[0];'), ('=cache[0];', '=cache[0]; out[0]=src[i];')
        ]:
            self.assertIn(old, SUM)
            self.assertIsNone(lower(SUM.replace(old,new), 'blocks'), (old,new))
        for old, new in [('fmaxf','fmaf'), ('t[threadIdx.x],','t[threadIdx.x+gap],'),
                         ('+gap]', '+gap+1]'), ('gap=32','gap=31')]:
            self.assertIsNone(lower(MAX.replace(old,new), 'peak'), (old,new))
        self.assertIsNone(lower(DOT.replace('tid=threadIdx.x','tid=blockIdx.x'), 'dotpair'))

    def test_empty_like_binding_cannot_prove_compact_shape(self):
        wrapper = UNARY[UNARY.index('torch::Tensor square'):]
        cu = SUM + '\n' + wrapper.replace('poly<<<','blocks<<<').replace('(count+63)/64,64','(count+255)/256,256')
        with self.assertRaises(Unsupported):
            resolve(ONE,cu,'square',{})

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS required')
    def test_compact_launch_and_offsets(self):
        with session('mps'):
            fn = cp.RawKernel(SUM, 'blocks')
            data = np.zeros(257, dtype=np.float32)
            # Pair distant lanes before combining partials. A serial sum would lose 3.
            data[[0,1,128,129,256]] = [1e20,3,-1e20,5,-7]
            src = cp.asarray(np.r_[np.float32(9),data])[1:]
            dst = cp.ones(4,dtype=cp.float32)
            out = dst[1:3]
            n = np.int32(len(data))
            for grid, block, result, size in [(1,256,out,n),(3,256,out,n),(2,128,out,n),
                                               (2,256,dst,n),(2,256,src[:2],n),(2,256,out,n+np.int32(1)),
                                               (2,256,cp.ones(257,dtype=cp.float32),n)]:
                with self.assertRaises(Unsupported):
                    fn((grid,),(block,),(src,result,size))
            np.testing.assert_array_equal(dst.get(),np.ones(4))
            np.testing.assert_array_equal(src.get(),data)
            fn((2,),(256,),(src,out,n))
            np.testing.assert_array_equal(dst.get(),[1,8,-7,1])
            with self.assertRaises(Unsupported):
                cp.RawKernel(ENERGY,'energy')((3,),(128,),(src,dst[:3]))
            x = cp.asarray(-np.arange(1,66,dtype=np.float32))
            peak = cp.RawKernel(MAX,'peak')
            with self.assertRaises(Unsupported):
                peak((2,),(64,),(out,x,np.float32(-np.inf),np.int32(65)))
            peak((2,),(64,),(out,x,np.float32(-100),np.int32(65)))
            np.testing.assert_array_equal(dst.get(),[1,-1,-65,1])
