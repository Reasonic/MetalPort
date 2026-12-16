import cupy as cp
import torch
import numpy as np

module=cp.RawModule(code="""
extern "C" __global__ void move(const float *x, float *out, int n){
    int t=threadIdx.x+blockIdx.x*blockDim.x;
    if(t<n)out[n-1-t]=x[t]*GAIN+1;
}""",options=('-DGAIN=3',))
run=module.get_function('move')


def apply(x):
    a=cp.from_dlpack(x,copy=False)
    y=cp.empty_like(a)
    run(((x.numel()+63)//64,), (64,), (a,y,np.int32(x.numel())))
    return torch.from_dlpack(y)
