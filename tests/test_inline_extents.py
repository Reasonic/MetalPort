"""Packed rectangular kernels with independent size and allocation ordering."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch

from metalport.cuda_subset import lower
from metalport.extension_ops import load_inline
from metalport.runtime import session, Unsupported

CPP='torch::Tensor transform(torch::Tensor x);'
DEVICE="""
__global__ void invert(const float *src,float *dst,int rows,int cols) {
    int u=threadIdx.x + blockDim.x * blockIdx.x;
    int v=threadIdx.y + blockIdx.y * blockDim.y;
    if(u>=cols || v>=rows) return;
    int q=v*cols+u;
    dst[q]=1.0f-src[q];
}
"""
HOST="""
torch::Tensor transform(torch::Tensor x){
    const auto w=x.size(1);
    auto y=torch::empty_like(x);
    auto h=x.size(0);
    dim3 tile(8,4);
    dim3 blocks((w+7)/8,(h+3)/4);
    invert<<<blocks,tile>>>(x.data_ptr<float>(),y.data_ptr<float>(),h,w);
    return y;
}
"""


def bind(source=DEVICE+HOST,**options):
    return load_inline('example',CPP,source,functions=['transform'],**options).transform


@unittest.skipUnless(importlib.util.find_spec('pycparser'),'optional CUDA source parser')
class RectangularInline(unittest.TestCase):
    def test_linkage_and_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)/'build'
            fn=bind(with_cuda=True,build_directory=str(directory),extra_cuda_cflags=['-O2'])
            self.assertTrue(callable(fn))
            self.assertFalse(directory.exists())
        self.assertIsNone(lower(DEVICE,'invert'))
        self.assertIsNotNone(lower('extern "C" '+DEVICE,'invert'))
        for opts in (dict(with_cuda=1),dict(with_cuda=False),dict(build_directory=5),
                     dict(build_directory='a\x00b'),dict(extra_cuda_cflags=['--use_fast_math']),
                     dict(extra_include_paths=['.'])):
            with self.assertRaises(Unsupported):
                bind(**opts)

    def test_address_and_host_guards(self):
        for old,new in [('blockDim.x','blockDim.y'),('threadIdx.y','threadIdx.x'),
                        ('blockIdx.y','gridDim.y'),('u>=cols','u>cols'),('v*cols','v*rows'),
                        ('1.0f-src[q]','src[q+1]'),('size(0)','size(1)'),('auto h','double h'),
                        ('auto h','auto w'),('x.size(1)','y.size(1)'),('w+7','w+6'),
                        ('(),h,w','(),w,h'),('auto h','x.zero_(); auto h'),
                        ('auto h=x.size(0)','auto z=torch::empty_like(x)'),
                        ('__global__','static __global__'),('invert<<<','wrong<<<')]:
            with self.subTest(old=old),self.assertRaises(Unsupported):
                bind((DEVICE+HOST).replace(old,new))
        with self.assertRaises(Unsupported):
            bind(DEVICE+DEVICE+HOST)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_mps_matrix(self):
        with session('mps'):
            fn=bind()
            x=torch.arange(144,dtype=torch.float32,device='mps')[1:].view(11,13)
            actual=fn(x)
            self.assertTrue(actual.is_mps)
            self.assertTrue(torch.equal(actual.cpu(),1-x.cpu()))
            for value in (x.t(),x.flatten(),x[None],x.half(),x.cpu(),x[:0]):
                with self.assertRaises(Unsupported):
                    fn(value)
