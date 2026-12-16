extern "C" __global__ void elect(int *leader,int *votes,int *winners){
    __shared__ int first[1];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(!threadIdx.x) first[0]=-1;
    __syncthreads();
    votes[i]=atomicCAS(first,-1,i);
    __syncthreads();
    if(threadIdx.x==0){
        int old=atomicCAS(leader,-1,first[0]);
        winners[blockIdx.x]=old;
    }
}
