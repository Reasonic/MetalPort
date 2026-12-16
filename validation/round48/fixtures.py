"""Square shared tiles, including bank padding, reversed extents and arithmetic."""
TILED='''extern "C" __global__ void tiled(const float *src, float *out, int width, int height) {
    __shared__ float tile[16][17];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        tile[threadIdx.y][threadIdx.x] = src[y*width+x];
    }
    __syncthreads();
    x = blockIdx.y * blockDim.x + threadIdx.x;
    y = blockIdx.x * blockDim.y + threadIdx.y;
    if (x < height && y < width) {
        out[y*height+x] = tile[threadIdx.x][threadIdx.y];
    }
}'''
BIAS='''extern "C" __global__ void tilebias(float *dst,const float *x,const float *b,int rows,int cols) {
    __shared__ float buf[8][8];
    const int j=blockIdx.y*blockDim.y+threadIdx.y;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<rows && i<cols) buf[threadIdx.y][threadIdx.x]=x[j*cols+i]+b[i];
    __syncthreads();
    const int tx=blockIdx.y*blockDim.y+threadIdx.x;
    const int ty=blockDim.x*blockIdx.x+threadIdx.y;
    if (ty<cols && tx<rows) dst[tx+rows*ty]=buf[threadIdx.x][threadIdx.y];
}'''
MIX=TILED.replace('tiled(', 'tilemix(').replace('float *out','const float *other, float *out').replace(
    '[16][17]', '[32][32+1]').replace('src[y*width+x]','src[y*width+x]-other[y*width+x]')
SOURCES={'tiled':(TILED,16),'tilebias':(BIAS,8),'tilemix':(MIX,32)}
