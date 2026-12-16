"""Independent CUDA inputs for phased shared storage."""

SOURCES={
'cascade':'''extern "C" __global__ void cascade(const float* a, const float* b, float* out, int n) {
    __shared__ float y[64];
    __shared__ float x[64];
    const int lane=threadIdx.x;
    int i=blockIdx.x*blockDim.x+lane;
    x[lane]=i<n ? a[i]-b[i] : -1.0f;
    __syncthreads();
    y[lane]=x[(lane+1)%blockDim.x]+x[lane];
    __syncthreads();
    if(i<n) out[i]=y[blockDim.x-1-lane]-x[lane];
}''',
'pingpong':'''extern "C" __global__ void pingpong(const float* a,const float* b,float* out,int n){
    __shared__ float x[128];
    __shared__ float y[128];
    __shared__ float v[128];
    int lane=threadIdx.x;
    int i=blockIdx.x*blockDim.x+lane;
    x[lane]=i<n ? a[i] : 1.0f;
    v[lane]=i<n ? b[i] : 0.0f;
    __syncthreads();
    y[lane]=x[blockDim.x-1-lane]+v[lane];
    __syncthreads();
    x[lane]=y[lane]-y[(lane+1)%blockDim.x];
    v[lane]=y[blockDim.x-1-lane]*0.5f;
    __syncthreads();
    if(i>=n) return;
    out[i]=x[(lane+1)%blockDim.x]+v[lane];
}'''}
