#include <metal_stdlib>
using namespace metal;

// One thread per batch, deformation group, kernel point and output pixel.
// Packed prediction = interleaved (dy,dx) logits then mask logits.
kernel void sample_columns(device COL* out, device const SRC* a, device const SRC* b,
                           device const float* fa, device const float* fb,
                           device const PRED* pred, constant int& h, constant int& w,
                           constant float& limit, uint tid [[thread_position_in_grid]]) {
    const int pixels = h*w, p = int(tid)%pixels;
    const int point = int(tid)/pixels, tap = point%TAPS, n = point/TAPS;
    const int g = tap/POINTS, k = tap%POINTS;
    device const float* f = (g < GROUPS_PER_INPUT ? fa : fb) + n*2*pixels;
    device const SRC* src = (g < GROUPS_PER_INPUT ? a : b) + n*CHANNELS_PER_INPUT*pixels;
    const int z = (n*3*TAPS+2*tap)*pixels+p;
    float dy = limit*tanh(float(pred[z])) + f[pixels+p];
    float dx = limit*tanh(float(pred[z+pixels])) + f[p];
    float m = 1.f/(1.f+exp(-float(pred[((n*3+2)*TAPS+tap)*pixels+p])));
    float y = float(p/w-KH/2+k/KW)+dy, x = float(p%w-KW/2+k%KW)+dx;
    int row = ((n*TAPS+g*POINTS)*WIDTH+k)*pixels+p;
    if (!(x > -1 && y > -1 && x < w && y < h)) {
        for (int c=0;c<WIDTH;c++) out[row+c*POINTS*pixels]=COL(0);
        return;
    }
    int iy=int(floor(y)), ix=int(floor(x));
    float fy=y-iy, fx=x-ix;
    int base = (g%GROUPS_PER_INPUT)*WIDTH*pixels;
    int i0=max(iy,0)*w, i1=min(iy+1,h-1)*w;
    int j0=max(ix,0), j1=min(ix+1,w-1);
    float t=iy>=0 ? 1.f-fy : 0.f, u=iy+1<h ? fy : 0.f;
    float l=ix>=0 ? 1.f-fx : 0.f, r=ix+1<w ? fx : 0.f;
    for (int c=0;c<WIDTH;c++) {
        int q=base+c*pixels;
        float v = t*l*src[q+i0+j0] + t*r*src[q+i0+j1]
                + u*l*src[q+i1+j0] + u*r*src[q+i1+j1];
        out[row+c*POINTS*pixels] = COL(v*m);
    }
}
