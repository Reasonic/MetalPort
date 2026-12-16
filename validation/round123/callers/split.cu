extern "C" __global__ void split(const int *x,int *y) {
    unsigned t=threadIdx.x;
    if(t%32<16) y[t]=__shfl_xor_sync(0x0000ffffu,x[t],7,16);
    else y[t]=__shfl_up_sync(0xffff0000u,x[t],3,16);
}
