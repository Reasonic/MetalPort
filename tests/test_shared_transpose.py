import importlib.util
import unittest
import numpy as np
import torch

from metalport import cupy_ops as cp
from metalport.cuda_subset import lower, metal
from metalport.runtime import session, Unsupported
from validation.round48.fixtures import TILED, BIAS, MIX, SOURCES


@unittest.skipUnless(importlib.util.find_spec("pycparser"),"optional CUDA source parser")
class SharedTranspose(unittest.TestCase):
    def test_producer_owns_store(self):
        for k,(src,size) in SOURCES.items():
            plan=lower(src,k)
            self.assertEqual(plan.tile,size)
            self.assertEqual(plan.layouts[plan.output],'j')
            code=metal(plan)
            self.assertNotIn('threadgroup',code)
            self.assertIn(f'a{plan.output}[j]=',code)
        for size in (1,3,7,13,24,31,32):
            src=TILED.replace('[16][17]',f'[{size}][{size+1}]')
            self.assertEqual(lower(src,'tiled').tile,size)

    def test_reject_unproven(self):
        for old,new in [
            ('[16][17]','[16][15]'),('[16][17]','[33][34]'),('[16][17]','[16]'),
            ('int x =','const int x ='),('x < width','x <= width'),('y < height','y < width'),
            ('y*width+x','y*height+x'),('threadIdx.y][threadIdx.x','threadIdx.x][threadIdx.y'),
            ('__syncthreads();',''),('__syncthreads();','if(x<width)__syncthreads();'),
            ('__syncthreads();','return; __syncthreads();'),('blockIdx.y * blockDim.x','blockIdx.x * blockDim.x'),
            ('blockIdx.x * blockDim.y','blockIdx.x * blockDim.z'),('y = blockIdx.x','x = blockIdx.x'),
            ('x < height','x < width'),('y < width','y <= width'),('x < height &&','x < height ||'),
            ('threadIdx.x][threadIdx.y','threadIdx.y][threadIdx.x'),
            ('y*height+x','y*width+x'),('y*height+x','x*height+y'),
            ('= tile[','+= tile['),('= tile[','= 2.0f*tile['),
        ]:
            self.assertIn(old,TILED)
            self.assertIsNone(lower(TILED.replace(old,new),'tiled'),(old,new))
        self.assertIsNone(lower(BIAS.replace('b[i]','b[tx]'),'tilebias'))
        self.assertIsNone(lower(MIX.replace('[32+1]','[32-1]'),'tilemix'))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_square_launch_only(self):
        with session('mps') as counts:
            fn=cp.RawKernel(TILED,'tiled')
            w,h=np.int32(19),np.int32(7)
            x=cp.arange(134,dtype=cp.float32)[1:]
            buf=cp.ones(135,dtype=cp.float32)
            args=(x,buf[1:-1],w,h)
            for grid,block in [((2,1),(16,8)),((2,1),(16,32)),((3,1),(8,8)),
                               ((1,2),(16,16)),((2,2),(16,16))]:
                with self.assertRaises(Unsupported):
                    fn(grid,block,args)
            with self.assertRaises(Unsupported):
                fn((2,1),(16,16),(x,x,w,h))
            np.testing.assert_array_equal(buf.get(),np.ones(135))
            fn((2,1),(16,16),args)
            ref=np.arange(1,134).reshape(7,19).T
            np.testing.assert_array_equal(buf.get(),np.r_[1,ref.flatten(),1])
            self.assertEqual(counts['cuda_subset/tile_transpose'],1)
