import cupy as cp
from torch.utils.cpp_extension import load_inline

KERNEL = '''extern "C" __global__ void moments(const float *a, float *sum, const float *b,
                                         float *diff, float *product, int n) {
    for (int i=threadIdx.x+blockIdx.x*blockDim.x; i<n; i+=blockDim.x*gridDim.x) {
        float x=a[i];
        float y=b[i];
        diff[i]=x-y;
        product[i]=x*y;
        sum[i]=x+y;
    }
}'''
CPP = 'std::vector<torch::Tensor> stats(torch::Tensor a, torch::Tensor b);'
WRAPPER = '''
std::vector<torch::Tensor> stats(torch::Tensor a, torch::Tensor b) {
    auto prod = torch::empty_like(a);
    int n = a.numel();
    auto total = torch::zeros_like(a);
    auto delta = torch::empty_like(a);
    moments<<<11,128>>>(a.data_ptr<float>(), total.data_ptr<float>(), b.data_ptr<float>(),
                         delta.data_ptr<float>(), prod.data_ptr<float>(), n);
    return {delta, total, prod};
}'''


def build():
    return load_inline('stats119',cpp_sources=CPP,cuda_sources=KERNEL+WRAPPER,functions=['stats'])


def module():
    return cp.RawModule(code=KERNEL).get_function('moments')
