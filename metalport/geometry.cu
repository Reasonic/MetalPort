// Same XYZ convention, case table and shared edge numbering as cubes.metal.
// Host tests call the per-index bodies directly without a GPU.
#ifdef __CUDACC__
#include <cuda_fp16.h>
#define MP_INLINE __device__ __forceinline__
#else
#include <cmath>
using half = _Float16;
#define MP_INLINE inline
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline half __float2half_rn(float x) { return half(x); }
static inline float __half2float(half x) { return float(x); }
#endif

MP_INLINE void classify_one(int i, int* counts, int* cases, const float* field,
                            const int* table, int ny, int nz, int total, float iso) {
    int plane = ny*nz;
    bool x = i < total-plane, y = i%plane < plane-nz, z = i%nz < nz-1;
    bool center = field[i] >= iso;
    int edges = int(x && ((field[i+plane]>=iso) != center))
              + 2*int(y && ((field[i+nz]>=iso) != center))
              + 4*int(z && ((field[i+1]>=iso) != center));
    int code = 0;
    if (x && y && z) {
        code = int(center)+2*int(field[i+plane]>=iso)+4*int(field[i+plane+nz]>=iso)
             + 8*int(field[i+nz]>=iso)+16*int(field[i+1]>=iso)
             + 32*int(field[i+plane+1]>=iso)+64*int(field[i+plane+nz+1]>=iso)
             + 128*int(field[i+nz+1]>=iso);
    }
    cases[i] = edges+8*code;
    counts[i] = __popc(edges);
    counts[total+i] = table[code*16+15];
}

MP_INLINE void emit_one(int i, float* vertices, int* faces, const int* offsets,
                        const int* cases, const float* field, const int* table,
                        int ny, int nz, int total, float iso) {
    int c=cases[i], code=c>>3, edges=c&7;
    if (!edges && (code==0 || code==255)) return;
    int plane=ny*nz, strides[3]={plane,nz,1};
    int v=offsets[i]-__popc(edges);
    for (int axis=0; axis<3; ++axis) {
        if (edges & (1<<axis)) {
            float f=field[i], b=field[i+strides[axis]];
            float t=fminf(1.f,fmaxf(0.f,(iso-f)/(b-f)));
            vertices[3*v]=float(i/plane);
            vertices[3*v+1]=float((i/nz)%ny);
            vertices[3*v+2]=float(i%nz);
            vertices[3*v+axis]+=t;
            ++v;
        }
    }
    int start[12]={0,plane,nz,0,1,plane+1,nz+1,1,0,plane,plane+nz,nz};
    int axes[12]={0,1,0,1,0,1,0,1,2,2,2,2};
    int count=table[code*16+15], first=offsets[total+i]-count;
    for (int j=0;j<count*3;++j) {
        int e=table[code*16+j], point=i+start[e];
        int skip=(cases[point]&7) & (7<<axes[e]);
        faces[first*3+(j/3)*3+2-j%3]=offsets[point]-__popc(skip);
    }
}

MP_INLINE void activate_one(int i, half* out, const float* terms, int size, int width, int start) {
    int row=i/width, c=i%width;
    int x=start+row/(size*size), y=(row/size)%size, z=row%size;
    int step=size*size*width;
    float a=terms[(x*size+y)*width+c]+terms[step+(x*size+z)*width+c]
            +terms[2*step+(y*size+z)*width+c];
    float v=__half2float(__float2half_rn(a));
    out[i]=__float2half_rn(v/(1.f+expf(-v)));
}

#ifdef __CUDACC__
extern "C" __global__ void classify(int* counts,int* cases,const float* field,const int* table,
                                     int ny,int nz,int total,float iso) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<total) classify_one(i,counts,cases,field,table,ny,nz,total,iso);
}
extern "C" __global__ void emit_mesh(float* vertices,int* faces,const int* offsets,const int* cases,
                                     const float* field,const int* table,int ny,int nz,int total,float iso) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<total) emit_one(i,vertices,faces,offsets,cases,field,table,ny,nz,total,iso);
}
extern "C" __global__ void plane_silu(half* out,const float* terms,int size,int width,int start,int total) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<total) activate_one(i,out,terms,size,width,start);
}
#endif
