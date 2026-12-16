import cupy as cp
import numpy as np

update=cp.RawKernel('''extern "C" __global__ void update(const int n, const float *a, const float *b, float c, float *out){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<n) out[idx]=a[idx]*b[idx]+c;
}''','update')


def run(a,b,c,out):
    q=cp.cuda.get_current_stream()
    x,y,z=(cp.asarray(v,copy=False) for v in (a,b,out))
    update(((x.size+255)//256,),(256,),(np.int32(x.size),x,y,np.float32(c),z),stream=q)
    return q
