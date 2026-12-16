extern "C" __global__ void neighbors(const float *x,float *out,int delta){
    extern __shared__ float local[];
    unsigned lane=threadIdx.x, width=blockDim.x;
    unsigned i=blockIdx.x*width+lane;
    local[lane]=x[i];
    __syncthreads();
    unsigned other=(lane+delta)%width;
    out[i]=local[other]-local[lane];
}
