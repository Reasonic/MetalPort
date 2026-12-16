extern "C" __global__ void lookup(const float *x,const int *map,float *out,int n){
    for(int idx=blockIdx.x*blockDim.x+threadIdx.x;idx<n;idx+=blockDim.x*gridDim.x){
        out[idx]=x[map[idx]];
    }
}
