import importlib.util
import unittest
import numpy as np
import torch

from metalport import cupy_ops as cp
from metalport.cuda_subset import lower,metal
from metalport.runtime import Unsupported,session
from validation.round45.fixtures import MIX,TRANSPOSE,AFFINE,READ_T,SOURCES


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA source parser')
class Plane(unittest.TestCase):
    def test_index_proof(self):
        for name,kernel in SOURCES.items():
            p=lower(kernel,name)
            self.assertTrue(p.layouts)
            self.assertIn('uint2 p',metal(p))
            self.assertNotIn('threadIdx',metal(p))
        r=lower(TRANSPOSE,'mxpose')
        self.assertEqual(r.layouts,('j','i',None,None))
        self.assertEqual(r.args[-2:],('height','width'))
        self.assertEqual(lower(TRANSPOSE.replace('j>=rows || i>=cols','i>=cols || j>=rows'),'mxpose'),r)
        self.assertEqual(lower(AFFINE,'affine2').layouts[:4],('i','x','y','i'))

    def test_rejections(self):
        checks=[('mix2',MIX,[
             ('row<h','row<=h'),('row<h','row<w'),('row<h','col<h'),
             ('&&','||'),('&&','&'),('&& row<h',''),('threadIdx.y','threadIdx.z'),
             ('blockIdx.y','blockIdx.x'),('blockDim.y','blockDim.x'),
             ('row*w+col','row*h+col'),('row*w+col','row*w+col+1'),
             ('row*w+col','row*w+row'),('int index','int col'),
             ('out[index]','out[row]'),('b[index]','b[col+1]'),
             ('int h','float h'),('const int col','__shared__ float tmp[64]; const int col')]),
            ('mxpose',TRANSPOSE,[
             ('||','&&'),('i>=cols','i>cols'),('return;', 'return 1;'),
             ('i*rows+j','j*rows+i'),('i*rows+j','i*cols+j'),
             ('blockDim.y*blockIdx.y','blockDim.x*blockIdx.y'),
             ('j*cols+i','j*cols+threadIdx.x'),('int rows','int cols')]),
            ('readback',READ_T,[('other[w*y+x]','other[y]+other[x]'),
                                ('src[y+h*x]','src[y+w*x]')])]
        for name,code,changes in checks:
            for old,new in changes:
                with self.subTest(name=name,change=new):
                    self.assertIn(old,code)
                    self.assertIsNone(lower(code.replace(old,new),name))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_offsets_and_validation(self):
        with session('mps') as counts:
            x=cp.arange(37,dtype=cp.float32)[1:36]
            dest=cp.ones(37,dtype=cp.float32)
            y=dest[1:36]
            w,h=np.int32(7),np.int32(5)
            fn=cp.RawKernel(TRANSPOSE,'mxpose')
            g,b=(2,3),(4,2)
            args=(y,x,h,w)
            for badgrid,badblock in [((3,2),b),((1,3),b),((2,4),b),((2,),b),
                    (g,(4,)),(g,(0,2)),(g,(64,32)),((2,3,1),b),((True,3),b),
                    ((2**30,3),b),((2,3),(4,-1))]:
                with self.assertRaises(Unsupported):
                    fn(badgrid,badblock,args)
            for badargs in [(y,x,w,h),(y,x,int(h),w),(y,x,h,np.int32(0)),(y,x,h,np.int32(8)),
                            (dest,x,h,w),(y,x[:-1],h,w),(y,y,h,w),(y,dest[:35],h,w),
                            (y,x.reshape(5,7).T,h,w),(y,cp.ones(35,dtype=cp.float16),h,w)]:
                with self.assertRaises(Unsupported):
                    fn(g,b,badargs)
            for opts in [dict(shared_mem=4),dict(stream=object())]:
                with self.assertRaises(Unsupported):
                    fn(g,b,args,**opts)
            affine=cp.RawKernel(AFFINE,'affine2')
            with self.assertRaises(Unsupported):
                affine(g,b,(x,x[:5],x[:7],y,h,w))
            np.testing.assert_array_equal(dest.get(),np.ones(37))
            self.assertEqual(counts['cuda_subset/plane'],0)
            fn(g,b,args)
            ref=np.arange(1,36).reshape(5,7).T.flatten()
            np.testing.assert_array_equal(dest.get(),np.r_[1,ref,1])
            self.assertEqual(counts['cuda_subset/plane'],1)
