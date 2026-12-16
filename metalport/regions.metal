#include <metal_stdlib>
using namespace metal;

// One output bin per thread, in contiguous KCHW order.
inline float sample_roi(device const float *plane, float y, float x, int h, int w) {
    if (x < -1.f || x > w || y < -1.f || y > h) return 0.f;
    x=clamp(x,0.f,float(w-1));
    y=clamp(y,0.f,float(h-1));
    int x0=int(x), y0=int(y), x1=min(x0+1,w-1), y1=min(y0+1,h-1);
    float u=x-x0, v=y-y0;
    return (1-v)*(1-u)*plane[y0*w+x0]+(1-v)*u*plane[y0*w+x1]
           +v*(1-u)*plane[y1*w+x0]+v*u*plane[y1*w+x1];
}

kernel void roi_avg(device float *out, device const float *input, device const float *regions,
                    constant int &channels, constant int &height, constant int &width,
                    constant int &oh, constant int &ow, constant float &scale,
                    constant int &ratio, constant int &aligned, uint i [[thread_position_in_grid]]) {
    int bin_x=i%ow, bin_y=(i/ow)%oh;
    uint plane=i/(ow*oh);
    device const float *r=regions+5*(plane/channels);
    device const float *img=input+(int(r[0])*channels+plane%channels)*height*width;
    float shift=aligned ? 0.5f : 0.f;
    float left=r[1]*scale-shift, top=r[2]*scale-shift;
    float span_x=r[3]*scale-shift-left, span_y=r[4]*scale-shift-top;
    if (!aligned) {
        span_x=max(span_x,1.f);
        span_y=max(span_y,1.f);
    }
    float dx=span_x/ow, dy=span_y/oh;
    int nx=ratio>0 ? ratio : int(ceil(dx));
    int ny=ratio>0 ? ratio : int(ceil(dy));
    float sum=0.f;
    for (int iy=0;iy<ny;iy++) {
        float y=top+bin_y*dy+(iy+0.5f)*dy/ny;
        for (int ix=0;ix<nx;ix++) {
            float x=left+bin_x*dx+(ix+0.5f)*dx/nx;
            sum+=sample_roi(img,y,x,height,width);
        }
    }
    out[i]=sum/max(nx*ny,1);
}
