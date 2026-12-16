template<int Power> __device__ float series(float x) {
 float total=0;
 for(int i=0;i<Power;i++){total=total*x+1.0f;}
 return total;
}
extern "C" __global__ void energy(const float *x,float *out,int n, int stride){
 int i=threadIdx.x+blockIdx.x*blockDim.x;
 if(i>=n)return;
 float acc=0;
 for (int k=0;k<stride;k++){
  float t=x[i*stride+k];
  if(t>3.f) break;
  if(t<0)continue;
  acc+=series<3>(t);
 }
 out[i]=acc;
}
