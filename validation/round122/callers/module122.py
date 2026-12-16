import cupy as cp
import numpy as np

source = """
namespace ops {
template<class T, int Steps>
__global__ void iterate(const T *x,T *out,int n){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=n) return;
    float z=float(x[i]);
    for(int j=0;j<Steps;j++) z=z*0.5f+SHIFT;
    out[i]=T(z);
}
}
"""


def apply(x, name):
    module=cp.RawModule(code=source,options=('-std=c++17','-DSHIFT=3'),
        name_expressions=('ops::iterate<float,3>','ops::iterate<half,5>'))
    f=module.get_function(name)
    a=cp.asarray(x)
    y=cp.empty_like(a)
    f(((x.size+127)//128,),(128,),(a,y,np.int32(x.size)))
    return cp.asnumpy(y)
