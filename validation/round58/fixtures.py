AFFINE='''extern "C" __global__ void affine(const float *x,float *out,float scale,int n) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
        float v=x[i]*scale;
        out[i]=v+0.125f;
    }
}'''
GATE='''extern "C" __global__ void gate(float *out,const float *a,const float *b,int length) {
    int idx=blockDim.x*blockIdx.x+threadIdx.x;
    for(;idx<length;idx+=gridDim.x*blockDim.x)
        out[idx]=a[idx]>0.0f ? a[idx]*b[idx] : -b[idx];
}'''
