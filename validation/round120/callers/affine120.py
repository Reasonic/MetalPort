import cupy as cp
from torch.utils.cpp_extension import load_inline

KERNEL = '''__device__ __forceinline__ float limit(float x) {
    return fmaxf(-4.0f, fminf(x, 4.0f));
}
__device__ inline float normalize(const float x, float y) {
    return limit(x * rsqrtf(fmaf(y, y, 0.25f)));
}
__device__ float combine(float x, float y, float z) {
    return fmaf(normalize(x, y), z, 0.125f);
}
extern "C" __global__ void normalized(const float *a, const float *b, float gain, float *out, int n) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if (i<n) out[i]=combine(a[i], b[i], gain);
}'''
CPP = 'torch::Tensor project(torch::Tensor x, torch::Tensor y, float gain);'
WRAPPER = '''
torch::Tensor project(torch::Tensor x, torch::Tensor y, float gain) {
    auto z = torch::empty_like(x);
    int n = x.numel();
    normalized<<<(n+255)/256,256>>>(x.data_ptr<float>(),y.data_ptr<float>(),gain,z.data_ptr<float>(),n);
    return z;
}'''


def build():
    return load_inline('norm120',cpp_sources=CPP,cuda_sources=KERNEL+WRAPPER,functions=['project'],
                       extra_cuda_cflags=['-std=c++17']).project


def raw():
    return cp.RawKernel(KERNEL,'normalized')


def module():
    return cp.RawModule(code=KERNEL).get_function('normalized')
