"""Independent packed volume layouts, axis broadcasts and a held-out guidance caller."""

VOLUME='''extern "C" __global__ void volumetric(const float *x, const float *bias,
    const float *mask, float *out, int depth, int height, int width) {
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    int row=blockIdx.y*blockDim.y+threadIdx.y;
    const int plane=blockIdx.z*blockDim.z+threadIdx.z;
    if (col<width && row<height && plane<depth) {
        int idx=(plane*height+row)*width+col;
        out[idx]=(x[idx]+bias[plane])*mask[row*width+col];
    }
}'''
MOVE='''extern "C" __global__ void move3(float *dst,const float *src, int xlen,int zlen,int ylen) {
    const int b=blockDim.z*blockIdx.z+threadIdx.z;
    const int h=blockDim.y*blockIdx.y+threadIdx.y;
    const int d=blockDim.x*blockIdx.x+threadIdx.x;
    if (b>=zlen || (d>=xlen || h>=ylen)) return;
    int i=b*ylen*xlen+h*xlen+d;
    dst[(h*zlen+b)*xlen+d]=src[i];
}'''
MIX='''extern "C" __global__ void affine3(const float *a,const float *b, float scale,
                                    float *output,int m,int n,int k) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int j=blockIdx.y*blockDim.y+threadIdx.y;
    int l=blockIdx.z*blockDim.z+threadIdx.z;
    if (j<m && i<n && l<k) {
        const int p=l+i*k;
        const float f=a[p*m+j]+scale*b[i*k+l];
        output[(j*n+i)*k+l]=f>0.0f ? f : -f;
    }
}'''
GUIDE='''extern "C" __global__ void guidance(const float *cond,const float *base,float gain,
    float *prediction,int frames,int pixels,int channels) {
    int channel=blockIdx.z*blockDim.z+threadIdx.z;
    int pixel=blockDim.x*blockIdx.x+threadIdx.x;
    int frame=blockIdx.y*blockDim.y+threadIdx.y;
    if (pixel>=pixels || frame>=frames || channel>=channels) return;
    int index=pixel+pixels*(frame+frames*channel);
    float residual=cond[index]-base[index];
    prediction[index]=base[index]+gain*residual;
}'''
SOURCES=dict(volumetric=VOLUME,move3=MOVE,affine3=MIX)
