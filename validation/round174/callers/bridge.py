"""A plain CuPy caller for local DLPack and stream hand-offs."""

import cupy as cp
import torch

src = """
extern "C" __global__ void scale(const float* x, float* y, float k, int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=x[i]*k+1;
}
"""


def borrow():
    return cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)


def default():
    return cp.cuda.ExternalStream(
        ptr=torch.cuda.default_stream().cuda_stream, device_id=0
    )


def invoke(x, y, stream=None, ptr=False):
    op = cp.RawKernel(src, "scale")
    srcbuf = x.data.ptr if ptr else x
    op(
        ((x.size + 63) // 64,),
        (64,),
        (srcbuf, y, cp.float32(2), cp.int32(x.size)),
        stream=stream,
    )
