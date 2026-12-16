from torch.utils.cpp_extension import load_inline

cpp = """
#include <torch/extension.h>
std::vector<torch::Tensor> split_features(torch::Tensor x, float scale);
"""

cu = """
#include <torch/extension.h>
#include <ATen/Dispatch.h>
template<class T>
__global__ void parts(const T *x,T *y,T *z,int n,float scale){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) {
        float t=float(x[i]);
        y[i]=T(t*scale);
        z[n-1-i]=T(t*t-1.f);
    }
}

std::vector<torch::Tensor> split_features(torch::Tensor x,float scale){
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "GPU data required");
    auto y=torch::empty_like(x);
    auto z=torch::empty_like(x);
    int n=x.numel();
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "split_features", ([&] {
        parts<scalar_t><<<(n+127)/128,128>>>(
            x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(), n, scale);
    }));
    return {y,z};
}
"""

ops=load_inline('paired',cpp,cu,functions=['split_features'])
