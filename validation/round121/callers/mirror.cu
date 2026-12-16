extern "C" __global__ void mirror(const float*x,float*y) {
  __shared__ float cache[128];
  int j = threadIdx.x;
  int i=blockIdx.x*blockDim.x+j;
  cache[j]=x[i];
  __syncthreads();
  y[i]=cache[blockDim.x-1-j]+x[i];
}
