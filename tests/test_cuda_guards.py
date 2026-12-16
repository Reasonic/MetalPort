import importlib.util
import unittest

import numpy as np
import torch
from metalport import cupy_ops as cp
from metalport.cuda_binding import resolve
from metalport.cuda_subset import lower,metal
from metalport.padding import pad
from metalport.runtime import Unsupported,session
from validation.round44.fixtures import REVERSE,EDGE,GATE,CPP,CU


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA source parser')
class Guarded(unittest.TestCase):
    def test_barrier_and_guards(self):
        code=metal(lower(EDGE,'edge'))
        self.assertLess(code.index('threadgroup_barrier'),code.index('return;'))
        self.assertNotIn('threadIdx',code)
        self.assertIn('const float v0=',code)
        for old,new in [('i<n ?', 'i<=n ?'),('i<n ?', 'n<i ?'),('i<n ? x[i] : -0.25f','x[i]'),
                        ('-0.25f','x[i]'),('-0.25f','-x[i]'),('-0.25f','x[i+1]'),
                        ('__syncthreads();','if(i<n) __syncthreads();'),
                        ('__syncthreads();','if(i>=n)return; __syncthreads();'),
                        ('if (i<n) ',''),('buf[threadIdx.x]','buf[i]'),('y[i]','y[i+1]')]:
            self.assertIsNone(lower(REVERSE.replace(old,new),'reflect'),new)
        for old,new in [('i>=n','i>n'),('return;', 'return 1;'),('return;', 'x[i];'),
                        ('float r=', 'float x='),('float r=', 'float i='),('float r=', 'int r='),
                        ('float z=x[i]', 'float z=z'),('z>0.0f','x[i+1]>0.0f'),
                        ('z>0.0f','z=0.0f'),('y[i]=','z=x[i];y[i]=')]:
            self.assertIsNone(lower(GATE.replace(old,new),'gate'),new)
        with self.assertRaises(Unsupported):
            resolve(CPP,CU.replace('(n+63)/64,64','(n+31)/32,32'),'contrast',{})

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_short_block_and_canaries(self):
        with session('mps'):
            fn=cp.RawKernel(REVERSE,'reflect')
            for n in (1,31,33,63,64,65,95,97,127,128,129):
                x=cp.arange(n,dtype=cp.float32)
                out=cp.ones(n+2,dtype=cp.float32)
                args=(x,out[1:-1],np.int32(n))
                grid=((n+63)//64,)
                for bad in ((x,x,np.int32(n)),(x,out[1:-1],np.int32(n+1))):
                    with self.assertRaises(Unsupported):
                        fn(grid,(64,),bad)
                np.testing.assert_array_equal(out.get(),np.ones(n+2))
                fn(grid,(64,),args)
                ref=np.pad(np.arange(n,dtype=np.float32),(0,-n%64),constant_values=-.25)
                np.testing.assert_array_equal(out.get(),np.r_[1,ref.reshape(-1,64)[:,::-1].flatten()[:n],1])


class VectorPad(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_nonzero_fill(self):
        with session('mps'):
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                a=torch.arange(1048588).remainder(11).to(dtype)
                x=a.to('mps')[1:]
                for bounds,value in [((3,7),-.25),((0,53),-torch.inf),((0,0),0)]:
                    out=pad(x,bounds,value=value)
                    ref=torch.nn.functional.pad(a[1:],bounds,value=value)
                    self.assertNotEqual(out.data_ptr(),x.data_ptr())
                    torch.testing.assert_close(out.cpu(),ref,rtol=0,atol=0)

    def test_gradient_and_crop_passthrough(self):
        x=torch.arange(7,dtype=torch.float32,requires_grad=True)
        pad(x,(-1,2)).sum().backward()
        torch.testing.assert_close(x.grad,torch.tensor([0.,1.,1.,1.,1.,1.,1.]))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_negative_bounds_and_offsets(self):
        from metalport.padding import constant_pad_nd
        with session('mps'):
            a=torch.arange(31,dtype=torch.float32)
            x=a.to('mps')[1::2]
            for fn in (pad,constant_pad_nd):
                for bounds in ((-3,4),(2,-5),(-4,-2),(-15,5),(1,-15),(-7,-8)):
                    got=fn(x,bounds,value=-.25)
                    ref=torch.constant_pad_nd(a[1::2],bounds,-.25)
                    self.assertTrue(got.is_mps)
                    torch.testing.assert_close(got.cpu(),ref,rtol=0,atol=0)
                for bad in ((-10,-6),(-16,8),(8,-16)):
                    with self.assertRaises(RuntimeError):
                        fn(x,bad)

    def test_constant_pad_gradient(self):
        from metalport.padding import constant_pad_nd
        x=torch.arange(8,dtype=torch.float32,requires_grad=True)
        constant_pad_nd(x,(2,-2)).sum().backward()
        torch.testing.assert_close(x.grad,torch.tensor([1.,1.,1.,1.,1.,1.,0.,0.]))
