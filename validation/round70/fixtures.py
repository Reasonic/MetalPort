"""Pitches in float elements, independent of the logical bounds."""
BLEND='''extern "C" __global__ void blend(const float *x,const float *y,float *out,float s,
    int rows,int cols,int xs,int ys,int os) {
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    int v=blockIdx.y*blockDim.y+threadIdx.y;
    if(u<cols && v<rows) {
        const int i=xs*v+u;
        int j=u+v*ys;
        out[v*os+u]=x[i]+s*y[j];
    }
}'''
SWAP='''extern "C" __global__ void swap2(float *dest,const float *src,const float *bias,
    int ld,int h,int w,int stride) {
    int y=blockDim.y*blockIdx.y+threadIdx.y;
    const int x=blockDim.x*blockIdx.x+threadIdx.x;
    if(y>=h || x>=w) return;
    dest[x*ld+y]=src[x+stride*y]+bias[x];
}'''
PACK='''extern "C" __global__ void pack(const float *data,float *dst,int width,int pitch,int height){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x<width && y<height) dst[y*width+x]=data[pitch*y+x];
}'''
SOURCES=dict(blend=BLEND,swap2=SWAP,pack=PACK)
