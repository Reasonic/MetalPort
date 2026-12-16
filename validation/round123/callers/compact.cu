extern "C" __global__ void compact(const int *x, int *ranks, int *leaders, int *counts) {
    unsigned t=threadIdx.x+blockIdx.x*blockDim.x;
    unsigned lane=t%32;
    unsigned valid=__ballot_sync(0xffffffff,x[t]>0);
    unsigned below=(1u<<lane)-1u;
    int rank=-1,first=-1;
    if(x[t]>0) {
        rank=__popc(valid&below);
        first=__shfl_sync(valid,x[t],__ffs(valid)-1);
    }
    ranks[t]=rank;
    leaders[t]=first;
    if(!lane) counts[t/32]=__popc(valid);
}
