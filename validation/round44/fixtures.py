"""Synthetic transfers for checked control flow and partial blocks."""
REVERSE='''extern "C" __global__ void reflect(const float *x, float *y, int n) {
    __shared__ float buf[64];
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    buf[threadIdx.x]=i<n ? x[i] : -0.25f;
    __syncthreads();
    if (i<n) y[i]=buf[blockDim.x-1-threadIdx.x];
}'''
GATE='''extern "C" __global__ void gate(const float *x, float *y, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const float z=x[i]-0.125f;
    float r=z>0.0f ? z : 0.2f*z;
    y[i]=r+0.25f*x[i];
}'''
EDGE='''extern "C" __global__ void edge(const float *x, float *y, int n) {
    __shared__ float tile[64];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    tile[threadIdx.x]=i<n ? x[i]*x[i] : 0.0f;
    __syncthreads();
    if(i<n) {
        const float d=tile[(threadIdx.x+1)%blockDim.x]-tile[threadIdx.x];
        y[i]=d<0.0f ? -d : d;
    }
}'''
CPP='torch::Tensor contrast(torch::Tensor input);'
CU=EDGE+'''
torch::Tensor contrast(torch::Tensor input) {
    auto out=torch::empty_like(input);
    int n=input.numel();
    edge<<<(n+63)/64,64>>>(input.data_ptr<float>(),out.data_ptr<float>(),n);
    return out;
}'''
