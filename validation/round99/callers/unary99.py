import cupy as cp
import numpy as np

op=cp.RawKernel(code="""extern "C" __global__ void nonlinear(const float *x, float *y, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        float a=fabsf(x[i]);
        float b=expf(-a)+logf(1.0f+a);
        float c=cosf(x[i])*sinf(x[i]);
        y[i]=tanhf(x[i])*sqrtf(a+0.125f)+b+c;
    }
}""",name="nonlinear",options=('--std=c++17',),backend='nvrtc')


def run(src,out):
    x,y=cp.asarray(src,copy=False),cp.asarray(out,copy=False)
    op(((x.size+127)//128,),(128,),(x,y,np.int32(x.size)),stream=cp.cuda.get_current_stream())
