from torch.utils.cpp_extension import load_inline

cpp = """
#include <torch/extension.h>
torch::Tensor pipeline(torch::Tensor, float, int);
"""

cu = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void repeat_poly(float *dst, const float *src, int n, float a, int r) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float p = src[idx];
    for(int j=0; j<r; ++j) p = (p * p + a) * 0.25f;
    dst[idx] = p;
}

__global__ void scatter_back(int n, const float *src, float *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[n-1-i] = src[i];
}

torch::Tensor pipeline(torch::Tensor x, float strength, int reps) {
    int n=x.numel();
    auto tmp=torch::empty_like(x);
    auto y=torch::empty_like(tmp);
    const int threads = 64;
    int blocks=(n+threads-1)/threads;
    repeat_poly<<<blocks,threads>>>(tmp.data_ptr<float>(),x.data_ptr<float>(),n,strength,reps);
    scatter_back<<<blocks,threads>>>(n,tmp.data_ptr<float>(),y.data_ptr<float>());
    return y;
}
"""
ops = load_inline("two_stage", cpp, cu, functions=["pipeline"])
