#include <torch/extension.h>
__global__ void shift_kernel(const float *x, float *y, int n, int shift) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) y[i] = x[(i+shift)%n];
}
__global__ void affine_kernel(const float *x,const float *b,float *y,int n,float gain) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) y[i] = x[i]*gain+b[i];
}
torch::Tensor affine(torch::Tensor x, torch::Tensor bias, float gain) {
    TORCH_CHECK(x.numel()==bias.numel());
    auto y = torch::empty_like(x);
    int n = x.numel();
    affine_kernel<<<(n+63)/64,64>>>(x.data_ptr<float>(),bias.data_ptr<float>(),y.data_ptr<float>(),n,gain);
    return y;
}
torch::Tensor rotate(torch::Tensor x, int shift) {
    auto y = torch::empty_like(x);
    int n = x.numel();
    shift_kernel<<<(n+63)/64,64>>>(x.data_ptr<float>(),y.data_ptr<float>(),n,shift);
    return y;
}
