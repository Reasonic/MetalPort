POINT='''extern "C" __global__ void combine(const float *a, float scale, const float *b, float *y, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { y[i]=(a[i]-b[i])*scale+0.125f*a[i]*b[i]; }
}'''
REVERSE='''extern "C" __global__ void reverse(const float *x, float *out) {
    __shared__ float buf[64];
    const int index=blockDim.x*blockIdx.x+threadIdx.x;
    buf[threadIdx.x]=-x[index];
    __syncthreads();
    out[index]=buf[blockDim.x-1-threadIdx.x];
}'''
NEIGHBOR='''extern "C" __global__ void neighbor(float *d, const float *v, const float *w) {
    __shared__ float local[128];
    int offset=blockIdx.x*blockDim.x+threadIdx.x;
    local[threadIdx.x]=v[offset]*w[offset];
    __syncthreads();
    d[offset]=local[(threadIdx.x+1)%blockDim.x]-local[threadIdx.x];
}'''
