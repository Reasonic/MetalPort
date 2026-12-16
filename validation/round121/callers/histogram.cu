extern "C" __global__ void aggregate(const int *ids,const float *w,int *counts,float *totals,int *lo,int *hi,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        int bin=ids[i];
        atomicAdd(counts+bin,1);
        atomicAdd(totals+bin,w[i]);
        atomicMin(lo+bin,i);
        atomicMax(hi+bin,i);
    }
}
