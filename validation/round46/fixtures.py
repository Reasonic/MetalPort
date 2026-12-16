"""CUDA shared-memory trees. The compiler must prove every synchronization point."""
SUM='''extern "C" __global__ void blocks(const float *src, float *out, int n) {
    __shared__ float cache[256];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    cache[threadIdx.x]=i<n ? src[i] : 0.0f;
    __syncthreads();
    for(int s=blockDim.x >> 1;s>0;s>>=1) {
        if(threadIdx.x<s) cache[threadIdx.x]+=cache[threadIdx.x+s];
        __syncthreads();
    }
    if(threadIdx.x==0) out[blockIdx.x]=cache[0];
}'''
DOT='''extern "C" __global__ void dotpair(const float *x,const float *y,float *result,int length) {
    __shared__ float sums[128];
    const int tid=threadIdx.x;
    int idx=blockDim.x*blockIdx.x+tid;
    sums[tid]=idx<length ? x[idx]*y[idx] : 0.0f;
    __syncthreads();
    for(int step=blockDim.x/2; step>0; step/=2) {
        if(tid<step) { sums[tid]=sums[tid]+sums[tid+step]; }
        __syncthreads();
    }
    if(tid==0) { result[blockIdx.x]=sums[0]; }
}'''
MAX='''extern "C" __global__ void peak(float *dst,const float *a,float pad,int n) {
    __shared__ float t[64];
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    t[threadIdx.x]=k<n ? a[k] : pad;
    __syncthreads();
    for(int gap=32;gap>0;gap>>=1) {
        if(threadIdx.x<gap) t[threadIdx.x]=fmaxf(t[threadIdx.x],t[threadIdx.x+gap]);
        __syncthreads();
    }
    if(threadIdx.x==0) dst[blockIdx.x]=t[0];
}'''
MIN=MAX.replace('peak','low').replace('fmaxf','fminf')
ENERGY='''extern "C" __global__ void energy(const float *q,float *s) {
    __shared__ float values[128];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    values[threadIdx.x]=q[i]*q[i];
    __syncthreads();
    for(int width=64;width>0;width>>=1) {
        if(threadIdx.x<width) values[threadIdx.x]+=values[width+threadIdx.x];
        __syncthreads();
    }
    if(threadIdx.x==0) s[blockIdx.x]=values[0];
}'''
SOURCES={'blocks':SUM,'dotpair':DOT,'peak':MAX,'low':MIN,'energy':ENERGY}
