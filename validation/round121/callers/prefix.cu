extern "C" __global__ void prefix(const float *input,float *output){
    __shared__ float tiles[64];
    __shared__ float scratch[64];
    unsigned lane=threadIdx.x;
    unsigned row=blockIdx.x*64;
    tiles[lane]=input[row+lane];
    __syncthreads();
    for(int s=1;s<64;s*=2){
        float previous=lane>=s ? tiles[lane-s] : 0.f;
        scratch[lane]=tiles[lane]+previous;
        __syncthreads();
        tiles[lane]=scratch[lane];
        __syncthreads();
    }
    output[row+lane]=tiles[lane];
}
