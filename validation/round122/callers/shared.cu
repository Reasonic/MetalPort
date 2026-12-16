extern "C" __global__ void tally(const int *bin, const float *x, int *y, float *z){
    __shared__ int counts[16];
    __shared__ float sums[16];
    unsigned t=threadIdx.x;
    unsigned i=blockIdx.x*blockDim.x+t;
    if(t<16){counts[t]=0; sums[t]=0.f;}
    __syncthreads();
    atomicAdd(counts+bin[i],1);
    atomicAdd(sums+bin[i],x[i]);
    __syncthreads();
    if(t<16){
        y[16*blockIdx.x+t]=counts[t];
        z[16*blockIdx.x+t]=sums[t];
    }
}
