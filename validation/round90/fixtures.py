"""CUDA branch trees with different control, geometry and export styles."""

SOURCES={
'residual':'''extern "C" __global__ void residual(const float* a,const float* b,float* y,int n){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const float delta=a[i]-b[i];
    if(delta>0.5f){
        y[i]=b[i]+0.5f;
    }else if(delta< -0.5f){
        y[i]=b[i]-0.5f;
    }else{
        y[i]=a[i];
    }
}''',
'shrink':'''extern "C" __global__ void shrink(const float* a,const float* b,float* y,int n){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x){
        float r;
        if(a[i]>=0.25f) r=a[i]-0.25f;
        else if(a[i]<= -0.25f) r=a[i]+0.25f;
        else r=0.0f;
        y[i]=r+b[i];
    }
}''',
'plane':'''extern "C" __global__ void plane(const float* a,const float* b,float* y,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int row=blockIdx.y*blockDim.y+threadIdx.y;
    if(x<w && row<h){
        const int i=row*w+x;
        float v;
        if(a[i]<b[i]) {v=a[i];} else {v=b[i];}
        if(v<0.0f) y[i]=v*0.125f;
        else y[i]=v;
    }
}'''}

DECL='torch::Tensor blend(torch::Tensor x,torch::Tensor z);'

def wrapper(name):
    if name=='plane':
        grid='''int w=x.size(1); int h=x.size(0);
    dim3 block(16,8);
    dim3 grid((w+15)/16,(h+7)/8);'''
        sizes='w,h'
    else:
        grid='''const int n=x.numel();
    constexpr int block=128;
    const int grid=(n+block-1)/block;'''
        sizes='n'
    return SOURCES[name]+f'''
torch::Tensor blend(torch::Tensor x,torch::Tensor z){{
    auto out=torch::empty_like(x);
    {grid}
    {name}<<<grid,block>>>(x.data_ptr<float>(),z.data_ptr<float>(),out.data_ptr<float>(),{sizes});
    return out;
}}'''
