CPP='torch::Tensor blend(torch::Tensor a, torch::Tensor b);'
CU='''#include <torch/extension.h>
extern "C" __global__ void interpolate(const float *x, const float *y, float *z, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) { z[i]=x[i]+0.25f*(y[i]-x[i]); }
}
torch::Tensor blend(torch::Tensor a, torch::Tensor b) {
    auto out = torch::empty_like(a);
    int n = a.numel();
    interpolate<<<(n+127)/128,128>>>(b.data_ptr<float>(), a.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}'''
FILES='#include <torch/extension.h>\n'+CPP+'''
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
    m.def("combine", &blend);
}
'''
ONE='torch::Tensor square(torch::Tensor src);'
UNARY='''#include <torch/extension.h>
extern "C" __global__ void poly(const float *x,float *y,int n) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t<n) y[t]=x[t]*x[t]-1.5f;
}
torch::Tensor square(torch::Tensor src){
    torch::Tensor dest=torch::empty_like(src);
    int count=src.numel();
    poly<<<(count+63)/64,64>>>(src.data_ptr<float>(),dest.data_ptr<float>(),count);
    return dest;
}'''
CALLER='''from torch.utils.cpp_extension import load, load_inline

def checked(cpp, cuda, func):
    return load_inline("custom", [cpp], [cuda], functions=[func], extra_cuda_cflags=["-O3"])

def files(paths):
    return load("from_files", sources=paths)
'''
