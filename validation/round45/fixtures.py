"""Independent small CUDA callers with rectangular launch and memory contracts."""
MIX='''extern "C" __global__ void mix2(const float* a, const float* b, float scale, float* out, int w, int h) {
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    int row=blockIdx.y*blockDim.y+threadIdx.y;
    if (col<w && row<h) {
        int index=row*w+col;
        const float z=a[index]+scale*b[index];
        out[index]=z<0.0f ? z*0.125f : z;
    }
}'''
TRANSPOSE='''extern "C" __global__ void mxpose(float* dest,const float* src,int rows,int cols) {
    int j=blockDim.y*blockIdx.y+threadIdx.y;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=rows || i>=cols) return;
    dest[i*rows+j]=src[j*cols+i];
}'''
AFFINE='''extern "C" __global__ void affine2(const float* a,const float* b,const float* gain,
                                       float* y,int height,int width) {
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    int v=blockDim.y*blockIdx.y+threadIdx.y;
    if(v<height && u<width) {
        const int i=u+width*v;
        y[i]=(a[i]+b[u])*gain[v];
    }
}'''
READ_T='''extern "C" __global__ void readback(const float* src,const float* other,float* dst,int w,int h) {
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=w || y>=h) { return; }
    dst[y*w+x]=src[y+h*x]-other[w*y+x];
}'''
SOURCES=dict(mix2=MIX,mxpose=TRANSPOSE,affine2=AFFINE,readback=READ_T)
