"""CUDA inputs with independent static threadgroup arrays."""

SOURCES={
'neighbors':'''extern "C" __global__ void neighbors(const float* a, const float* b, float* out, int n) {
    __shared__ float x[64];
    __shared__ float y[64];
    const int lane=threadIdx.x;
    int i=blockIdx.x*blockDim.x+lane;
    y[lane]=i<n ? b[i] : -2.0f;
    x[lane]=i<n ? a[i] : 1.0f;
    __syncthreads();
    if(i<n) out[i]=x[blockDim.x-1-lane]+y[(lane+1)%blockDim.x];
}''',
'blend':'''extern "C" __global__ void blend(const float* a, const float* b, float* out, int n) {
    __shared__ float left[128];
    __shared__ float right[128];
    __shared__ float same[128];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    left[threadIdx.x]=i<n ? a[i]*0.5f : 0.0f;
    right[threadIdx.x]=i<n ? b[i] : 0.0f;
    same[threadIdx.x]=i<n ? a[i]-b[i] : 0.0f;
    __syncthreads();
    if(i>=n) return;
    const float v=left[(threadIdx.x+1)%blockDim.x]+right[blockDim.x-1-threadIdx.x];
    out[i]=v-same[threadIdx.x];
}'''}

SOURCES['qualified']='''extern "C" __global__ void qualified(const float* __restrict__ a, const float* __restrict__ b,
                                               float* __restrict__ out, int n) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<n) out[i]=a[i]-0.5f*b[i];
}'''
