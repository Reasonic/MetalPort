#include <metal_stdlib>
using namespace metal;

// Four raster orders (row major, column major, then their reverses).
kernel void expand4(device float* y, device const float* x, constant int& h, constant int& w,
                    constant int& channels, uint tid [[thread_position_in_grid]]) {
    int s=h*w, p=int(tid)%s, c=int(tid)/s, n=c/channels;
    int j=(p%w)*h+p/w, base=(c+3*n*channels)*s, step=channels*s;
    float v=x[tid];
    y[base+p]=v;
    y[base+step+j]=v;
    y[base+2*step+s-1-p]=v;
    y[base+3*step+s-1-j]=v;
}

kernel void merge4(device float* y, device const float* x, constant int& h, constant int& w,
                   constant int& channels, uint tid [[thread_position_in_grid]]) {
    int s=h*w, p=int(tid)%s, c=int(tid)/s, n=c/channels;
    int j=(p%w)*h+p/w, base=(c+3*n*channels)*s, step=channels*s;
    y[tid]=x[base+p]+x[base+2*step+s-1-p]+x[base+step+j]+x[base+3*step+s-1-j];
}
