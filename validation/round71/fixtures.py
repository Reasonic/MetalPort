"""Bounded induction loops and independent tensor wrappers."""
TRITON='''import triton
import triton.language as tl

@triton.jit
def series(x,y,n,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    m=i<n
    v=tl.load(x+i,mask=m,other=0.).to(tl.float32)
    a=v
    for j in tl.static_range(1,5):
        a=a*v+j
    tl.store(y+i,a,mask=m)

@triton.jit
def refine(x,y,n,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    mask=i<n
    v=tl.load(x+i,mask=mask,other=0.).to(tl.float32)
    r=v*0.0+1.0
    for k in tl.static_range(3):
        r=r*(1.5-0.5*v*r*r)
    tl.store(y+i,r,mask=mask)
'''
DECL='torch::Tensor combine(torch::Tensor x, torch::Tensor y);'
PLANE='''extern "C" __global__ void combine2(const float *a,const float *b,float *z,int w,int h){
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    int row=blockIdx.y*blockDim.y+threadIdx.y;
    if(row<h && col<w){
        int i=w*row+col;
        z[i]=a[i]-b[i]*0.5f;
    }
}
torch::Tensor combine(torch::Tensor x, torch::Tensor y) {
    auto out=torch::empty_like(x);
    int rows=x.size(0);
    int cols=x.size(1);
    dim3 block(16,8);
    dim3 grid((cols+15)/16,(rows+7)/8);
    combine2<<<grid,block>>>(y.data_ptr<float>(),x.data_ptr<float>(),out.data_ptr<float>(),cols,rows);
    return out;
}'''
SINGLE='torch::Tensor transform(torch::Tensor input);'
VOLUME='''extern "C" __global__ void relu3(const float *a,float *b,int zlen,int ylen,int xlen) {
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int z=blockIdx.z*blockDim.z+threadIdx.z;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=xlen || y>=ylen || z>=zlen) return;
    int i=(z*ylen+y)*xlen+x;
    float v=a[i];
    b[i]=v<0.0f ? v*0.125f : v;
}
torch::Tensor transform(torch::Tensor input) {
    torch::Tensor dst=torch::empty_like(input);
    const int d=input.size(0);
    const int w=input.size(2);
    const int h=input.size(1);
    dim3 threads(8,4,2);
    dim3 blocks((w+threads.x-1)/threads.x,(h+threads.y-1)/threads.y,(d+threads.z-1)/threads.z);
    relu3<<<blocks,threads>>>(input.data_ptr<float>(),dst.data_ptr<float>(),d,h,w);
    return dst;
}'''
