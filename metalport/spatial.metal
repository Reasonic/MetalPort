#include <metal_stdlib>
using namespace metal;

// Flow is a pixel displacement (dx, dy). Share coordinates across channels.
kernel void warp_pixels(device TYPE* out, device const TYPE* src, device const float* flow,
                        constant int& h, constant int& w, constant int& channels,
                        constant int& border,
                        uint tid [[thread_position_in_grid]]) {
    int size = h*w, p = int(tid)%size, block = int(tid)/size;
    int chunks = (channels+7)/8, batch = block/chunks;
    int start = (block%chunks)*8, fi = batch*2*size+p;
    float x = float(p%w) + flow[fi], y = float(p/w) + flow[fi+size];
    if (border) {
        x = clamp(x,0.f,float(w-1));
        y = clamp(y,0.f,float(h-1));
    }
    int base = (batch*channels+start)*size;
    int count = min(8,channels-start);
    if (!(x > -1 && y > -1 && x < w && y < h)) {
        for (int c=0;c<count;c++) out[base+c*size+p]=TYPE(0);
        return;
    }
    int iy=int(floor(y)), ix=int(floor(x));
    float fy=y-iy, fx=x-ix;
    int i0=max(iy,0)*w, i1=min(iy+1,h-1)*w;
    int j0=max(ix,0), j1=min(ix+1,w-1);
    float t=iy>=0 ? 1.f-fy : 0.f, u=iy+1<h ? fy : 0.f;
    float l=ix>=0 ? 1.f-fx : 0.f, r=ix+1<w ? fx : 0.f;
    for (int c=0;c<count;c++) {
        int q = base+c*size;
        out[q+p] = TYPE(t*l*src[q+i0+j0] + t*r*src[q+i0+j1]
                      + u*l*src[q+i1+j0] + u*r*src[q+i1+j1]);
    }
}

kernel void shuffle_act(device TYPE* out, device const TYPE* src,
                        constant int& h, constant int& w, constant int& scale,
                        constant float& slope, uint tid [[thread_position_in_grid]]) {
    int p=int(tid)%(h*w), b=int(tid)/(h*w);
    int dest = b*h*w*scale*scale + ((p/w)*w*scale+p%w)*scale;
    for(int i=0;i<scale;++i) {
        for(int j=0;j<scale;++j) {
            float v=float(src[((b*scale+i)*scale+j)*h*w+p]);
            out[dest+i*w*scale+j]=TYPE(v>=0.f ? v : slope*v);
        }
    }
}
