import cupy as cp
import numpy as np
from torch.utils.cpp_extension import load_inline

KERNEL = '''extern "C" __global__ void blend(const float *x, const float *y, float *out, int n) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    const int step = gridDim.x * blockDim.x;
    while (i < n) {
        float z = x[i] - y[i];
        out[i] = z * z + 0.5f * x[i];
        i += step;
    }
}'''
CPP = 'torch::Tensor distance(torch::Tensor a, torch::Tensor b);'
CUDA = KERNEL + '''
torch::Tensor distance(torch::Tensor a, torch::Tensor b) {
    auto result = torch::empty_like(a);
    int n = a.numel();
    blend<<<3,128>>>(a.data_ptr<float>(), b.data_ptr<float>(), result.data_ptr<float>(), n);
    return result;
}'''


def build():
    return load_inline('grid118', cpp_sources=CPP, cuda_sources=CUDA, functions=['distance'])


def raw():
    return cp.RawKernel(KERNEL, 'blend')


def apply(kernel, a, b, out):
    kernel((3,), (128,), (a,b,out,np.int32(a.size)))
