extern "C" __global__ void rearrange(const float *x,float *y,int w,int h,int d){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    int j=threadIdx.y+blockIdx.y*blockDim.y;
    int k=threadIdx.z+blockIdx.z*blockDim.z;
    if(i<w && j<h && k<d){
        int dst=(i*h+j)*d+k;
        float v=x[(k*h+j)*w+i];
        y[dst]=v>0.f ? sqrtf(v) : v*0.125f;
    }
}
