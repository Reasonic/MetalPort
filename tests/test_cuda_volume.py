import importlib.util
from itertools import permutations
import unittest
import numpy as np
import torch

from metalport import cupy_ops as cp
from metalport.cuda_subset import lower,metal
from metalport.runtime import Unsupported,session
from validation.round69.fixtures import VOLUME,MOVE,MIX,GUIDE


def packed(order):
    axes=dict(x='d',y='h',z='b')
    expr=axes[order[0]]
    for axis in order[1:]:
        expr=f'({expr})*{axis}len+{axes[axis]}'
    return expr


def layout(expr):
    return MOVE.replace('b*ylen*xlen+h*xlen+d',expr)


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA parser')
class Volume(unittest.TestCase):
    def test_packed_addresses(self):
        for n in range(1,4):
            for order in permutations('xyz',n):
                plan=lower(layout(packed(order)),'move3')
                self.assertEqual(plan.layouts[1],''.join(order))
                code=metal(plan)
                self.assertIn('uint3 p',code)
                self.assertNotIn('blockIdx',code)
        self.assertEqual(lower(layout('d+xlen*(b*ylen+h)'),'move3'),lower(MOVE,'move3'))
        self.assertEqual(lower(MIX,'affine3').layouts[:4],('xzy','xz',None,'yxz'))
        self.assertEqual(lower(VOLUME,'volumetric').layouts[:4],('zyx','z','yx','zyx'))
        self.assertEqual(lower(GUIDE,'guidance').args[-3:],('height','width','depth'))

    def test_reject_unsafe_addresses_or_bounds(self):
        for bad in ['b*ylen+h+xlen*d','b*ylen*xlen+h*xlen+d+d','b*ylen*xlen+h*xlen+d-1',
                    'b*zlen*xlen+h*xlen+d','b*ylen*xlen+h*xlen+threadIdx.x',
                    'b*ylen*xlen+h*xlen+1','b*xlen*d+h','h*ylen+d','b+b','xlen','d%ylen',
                    'd+xlen*(h+ylen*h)','h*xlen+d+d-d','d+xlen*(h+ylen*(b+1))']:
            with self.subTest(bad=bad):
                self.assertIsNone(lower(layout(bad),'move3'))
        for old,new in [('(h*zlen+b)*xlen+d','h*xlen+d'),('b>=zlen','b>=ylen'),
                        ('b>=zlen','b>zlen'),('||','&&'),('b>=zlen || ',''),
                        ('b>=zlen','b>=zlen || b>=zlen'),('threadIdx.z','threadIdx.y'),
                        ('blockDim.z','blockDim.x'),('int b=', 'int h='),
                        ('return;','return 2;'),('int i=', '__syncthreads(); int i='),
                        ('const int b=', '__shared__ float t[2][2]; const int b=')]:
            with self.subTest(change=new):
                self.assertIn(old,MOVE)
                self.assertIsNone(lower(MOVE.replace(old,new),'move3'))
        self.assertIsNone(lower(MIX.replace('p*m+j','p*k+j'),'affine3'))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_every_address_family(self):
        dims=dict(x=7,y=5,z=3)
        targets=list(permutations('xyz'))
        reads=[order for n in (1,2,3) for order in permutations('xyz',n)]
        with session('mps') as counts:
            for i,order in enumerate(reads):
                dst=targets[i%len(targets)]
                source=layout(packed(order)).replace('(h*zlen+b)*xlen+d',packed(dst))
                kernel=cp.RawKernel(source,'move3')
                shape=tuple(dims[k] for k in order)
                data=np.arange(np.prod(shape),dtype=np.float32).reshape(shape)
                indices=dict(zip(dst,np.indices(tuple(dims[k] for k in dst))))
                gold=data[tuple(indices[k] for k in order)]
                output=cp.empty(105,dtype=cp.float32)
                kernel((2,3,2),(4,2,2),(output,cp.asarray(data),np.int32(7),np.int32(3),np.int32(5)))
                np.testing.assert_array_equal(output.get(),gold.flatten())
            self.assertEqual(counts['cuda_subset/volume'],15)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_launch_guards_and_offsets(self):
        with session('mps') as counts:
            fn=cp.RawKernel(MOVE,'move3')
            src=cp.arange(107,dtype=cp.float32)[1:106]
            pad=cp.ones(107,dtype=cp.float32)
            dst=pad[1:106]
            x,z,y=map(np.int32,(7,3,5))
            args=(dst,src,x,z,y)
            grid,block=(2,3,2),(4,2,2)
            for g,b in [(grid[:2],block),(grid,(4,2,0)),(grid,(4,2,True)),
                        ((2,3,1),block),((2,3,3),block),((2,3,1),(4,2,65)),
                        ((1,1,1),(16,16,8)),((1,1,1),(8,8,2**30))]:
                with self.assertRaises(Unsupported):
                    fn(g,b,args)
            for bad in [(dst,src,x,int(z),y),(dst,src,x,np.int32(0),y),
                        (dst,src,x,z,np.int32(6)),(dst,src,x,y,z),(dst,pad[:105],x,z,y),
                        (dst,src[:-1],x,z,y),(dst,src.reshape(15,7).T,x,z,y),
                        (dst,cp.ones(105,dtype=cp.float16),x,z,y)]:
                with self.assertRaises(Unsupported):
                    fn(grid,block,bad)
            long=cp.ones(65536,dtype=cp.float32)
            dest=cp.empty_like(long)
            for shape in [(1,1,65536),(1,65536,1)]:
                w,h,d=map(np.int32,shape)
                with self.assertRaises(Unsupported):
                    fn(shape,(1,1,1),(dest,long,w,d,h))
            vol=cp.RawKernel(VOLUME,'volumetric')
            for a,b in [(2,35),(3,15),(3,105)]:
                with self.assertRaises(Unsupported):
                    vol(grid,block,(src,cp.ones(a,dtype=cp.float32),cp.ones(b,dtype=cp.float32),
                                    dst,z,y,x))
            self.assertEqual(counts['cuda_subset/volume'],0)
            np.testing.assert_array_equal(pad.get(),np.ones(107))
            fn(grid,block,args)
            gold=np.arange(1,106).reshape(3,5,7).transpose(1,0,2).flatten()
            np.testing.assert_array_equal(pad.get(),np.r_[1,gold,1])
            self.assertEqual(counts['cuda_subset/volume'],1)
