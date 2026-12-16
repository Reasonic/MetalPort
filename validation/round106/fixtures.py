"""Equivalent clipping via per-lane returns and a uniform compile-time exit."""
DECL='torch::Tensor cap(torch::Tensor x);'
CUDA='''extern "C" __global__ void clip(const float* src, float* dst, int n) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=n) return;
    float v=src[i];
    if(v<0.0f){ dst[i]=0.0f; return; }
    if(v>6.0f){ dst[i]=6.0f; return; }
    dst[i]=v;
}'''
HOST='''
torch::Tensor cap(torch::Tensor x) {
    auto result=torch::empty_like(x);
    const int n=x.numel();
    clip<<<(n+127)/128,128>>>(x.data_ptr<float>(),result.data_ptr<float>(),n);
    return result;
}'''
TRITON='''import triton
import triton.language as tl

@triton.jit
def choose(src,dst,n,B:tl.constexpr,CAP:tl.constexpr):
    off=tl.program_id(0)*B+tl.arange(0,B)
    mask=off<n
    x=tl.load(src+off,mask=mask,other=0)
    z=tl.maximum(x,0.0)
    if not CAP:
        tl.store(dst+off,z,mask=mask)
        return
    y=tl.minimum(z,6.0)
    tl.store(dst+off,y,mask=mask)
'''
