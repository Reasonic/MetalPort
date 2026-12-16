extern "C" __global__ void warp_sum(const float *x,float *out){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=x[i];
    for(int s=16;s>0;s>>=1) v+=__shfl_down_sync(0xffffffff,v,s);
    if(i%32==0)out[i/32]=v;
}
