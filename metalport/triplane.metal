#include <metal_stdlib>
using namespace metal;

// Each thread computes one hidden feature at one voxel. No full XYZ array.
kernel void plane_silu(device half* out,device const float* terms,
                       constant int& size,constant int& width,constant int& start,
                       uint tid [[thread_position_in_grid]]) {
    int row=int(tid)/width, c=int(tid)%width;
    int x=start+row/(size*size), y=(row/size)%size, z=row%size;
    int step=size*size*width;
    float a=terms[(x*size+y)*width+c]+terms[step+(x*size+z)*width+c]
            +terms[2*step+(y*size+z)*width+c];
    float v=float(half(a));
    out[tid]=half(v/(1.f+exp(-v)));
}
