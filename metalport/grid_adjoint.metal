#include <metal_stdlib>
using namespace metal;

// Normalized coordinate and its derivative after padding.
inline float2 pixel(float u,int n,int aligned,int padding) {
    float scale=(aligned ? n-1 : n)*0.5f;
    // Keep the unnormalization order at half-pixel boundaries.
    volatile float shifted=u+1.f;
    volatile float scaled=shifted*float(aligned ? n-1 : n);
    float v=(scaled-(aligned ? 0.f : 1.f))*0.5f;
    if (!padding) return float2(v,scale);
    if (padding==2 && n>1) {
        float lo=aligned ? 0.f : -.5f;
        float span=aligned ? n-1 : n;
        float r=v-lo;
        float phase=r-floor(r/(2.f*span))*(2.f*span);
        v=lo+(phase>span ? 2.f*span-phase : phase);
        if (phase>span) scale=-scale;
    }
    if (v<=0.f || v>=n-1) scale=0.f;
    return float2(clamp(v,0.f,float(n-1)),scale);
}

kernel void grid_adjoint(device atomic_float *dx,device float *dg,device const float *grad,
                         device const float *image,device const float *grid,
                         constant int &c,constant int &h,constant int &w,constant int &area,
                         constant int &mode,constant int &padding,constant int &aligned,
                         constant int &write_image,uint i [[thread_position_in_grid]]) {
    float2 x=pixel(grid[2*i],w,aligned,padding);
    float2 y=pixel(grid[2*i+1],h,aligned,padding);
    int left=int(mode ? rint(x.x) : floor(x.x)), top=int(mode ? rint(y.x) : floor(y.x));
    float fx=x.x-left, fy=y.x-top;
    int batch=i/area;
    float gx=0.f, gy=0.f;
    for (int j=0;j<(mode ? 1 : 2);j++) {
        int row=top+j;
        if (row<0 || row>=h) continue;
        for (int k=0;k<(mode ? 1 : 2);k++) {
            int col=left+k;
            if (col<0 || col>=w) continue;
            float wx=k ? fx : 1.f-fx, wy=j ? fy : 1.f-fy;
            float weight=mode ? 1.f : wx*wy;
            float dot=0.f;
            for (int ch=0;ch<c;ch++) {
                int plane=batch*c+ch;
                int idx=(plane*h+row)*w+col;
                float g=grad[plane*area+i%area];
                if (write_image) atomic_fetch_add_explicit(dx+idx,g*weight,memory_order_relaxed);
                if (!mode) dot=fma(g,image[idx],dot);
            }
            gx+=(k ? wy : -wy)*dot;
            gy+=(j ? wx : -wx)*dot;
        }
    }
    dg[2*i]=gx*x.y;
    dg[2*i+1]=gy*y.y;
}

// Use the same unnormalization, tie ordering and reflection as grid_adjoint.
// Both buffers are materialized in logical order before launch.
kernel void grid_forward(device float *out,device const float *image,device const float *grid,
                         constant int &c,constant int &h,constant int &w,constant int &area,
                         constant int &mode,constant int &padding,constant int &aligned,
                         uint i [[thread_position_in_grid]]) {
    int plane=int(i)/area;
    int pos=(plane/c)*area+int(i)%area;
    float x=pixel(grid[2*pos],w,aligned,padding).x;
    float y=pixel(grid[2*pos+1],h,aligned,padding).x;
    // Avoid integer conversion for distant out-of-image coordinates.
    if (!(x>=-1.f && x<=float(w) && y>=-1.f && y<=float(h))) {
        out[i]=0.f;
        return;
    }
    int left=int(mode ? rint(x) : floor(x)), top=int(mode ? rint(y) : floor(y));
    float fx=x-left, fy=y-top;
    float sum=0.f;
    for (int j=0;j<(mode ? 1 : 2);j++) {
        int row=top+j;
        if (row<0 || row>=h) continue;
        for (int k=0;k<(mode ? 1 : 2);k++) {
            int col=left+k;
            if (col<0 || col>=w) continue;
            float weight=mode ? 1.f : (k ? fx : 1.f-fx)*(j ? fy : 1.f-fy);
            sum+=weight*image[(plane*h+row)*w+col];
        }
    }
    out[i]=sum;
}
