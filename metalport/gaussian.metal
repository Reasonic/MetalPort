#include <metal_stdlib>
using namespace metal;

// Project the three rotated ellipsoid axes, then invert their 2D covariance.
kernel void project(device float4 *out, device float *depth, device const float *points,
                    device const float *cam, constant int &stride, constant int &w,
                    constant int &h, constant float &fx, constant float &fy,
                    uint id [[thread_position_in_grid]]) {
    device const float *p = points + id*stride;
    float3 pos = float3(p[0],p[1],p[2]), scale = float3(p[3],p[4],p[5]);
    float3 r0 = float3(cam[0],cam[1],cam[2]);
    float3 r1 = float3(cam[4],cam[5],cam[6]);
    float3 r2 = float3(cam[8],cam[9],cam[10]);
    float3 v = float3(dot(r0,pos)+cam[3],dot(r1,pos)+cam[7],dot(r2,pos)+cam[11]);
    depth[id] = v.z;
    device float4 *o = out + id*3;
    o[0] = o[1] = o[2] = float4(0);
    if (v.z<=.2f || p[10]<1.f/255.f) return;
    float2 focal = float2(fx,fy), size = float2(w,h), xy = v.xy/v.z;
    float2 uv = xy*focal + .5f*(size-1.f);
    float2 limit = .65f*size/focal;
    xy = clamp(xy,-limit,limit);
    float4 q = float4(p[6],p[7],p[8],p[9]);
    q /= max(length(q),1.e-12f);
    float a=q.x,b=q.y,c=q.z,d=q.w;
    float3x3 axes = float3x3(float3(1-2*(c*c+d*d),2*(b*c+a*d),2*(b*d-a*c)),
                             float3(2*(b*c-a*d),1-2*(b*b+d*d),2*(c*d+a*b)),
                             float3(2*(b*d+a*c),2*(c*d-a*b),1-2*(b*b+c*c)));
    float3 dx = ((r0-xy.x*r2)*axes)*scale*(fx/v.z);
    float3 dy = ((r1-xy.y*r2)*axes)*scale*(fy/v.z);
    float xx=dot(dx,dx)+.3f, yy=dot(dy,dy)+.3f, crossTerm=dot(dx,dy);
    float det=xx*yy-crossTerm*crossTerm;
    if (det<=0) return;
    float2 radius=sqrt(float2(xx,yy)*(2*log(255.f*p[10])));
    float3 color=.5f+.2820947918f*float3(p[11],p[12],p[13]);
    if (stride==23) {
        float3 dir=normalize(v.x*r0+v.y*r1+v.z*r2);
        color+=.4886025119f*(-dir.y*float3(p[14],p[15],p[16])
              +dir.z*float3(p[17],p[18],p[19])-dir.x*float3(p[20],p[21],p[22]));
    }
    o[0]=float4(uv,radius);
    o[1]=float4(float3(yy,-crossTerm,xx)/det,p[10]);
    o[2]=float4(max(color,0.f),v.z);
}

// A 32-bit mask preserves sorted order without atomic counters or fixed tile capacities.
kernel void bin_tiles(device uint *masks, device const float4 *rows, constant int &n,
                      constant int &nx, constant int &words,
                      uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i=tid/32, tile=i/words, j=(i%words)*32+lane;
    float2 center=float2(tile%nx,tile/nx)*8.f+3.5f;
    bool visible=false;
    if (j<uint(n)) {
        float4 box=rows[3*j];
        visible=all(abs(box.xy-center)<=box.zw+3.501f) && rows[3*j+1].w>0;
    }
    uint bits=simd_sum(visible ? 1u<<lane : 0u);
    if (lane==0) masks[i]=bits;
}

kernel void composite(device float *out, device const uint *masks, device const float4 *rows,
                      device const float *bg, constant int &w, constant int &h, constant int &words,
                      uint tid [[thread_position_in_grid]]) {
    int tile=tid/64, nx=(w+7)/8;
    int x=tile%nx*8+tid%8, y=tile/nx*8+tid%64/8;
    if (x>=w || y>=h) return;
    float3 rgb=0;
    float remain=1.f;
    bool done=false;
    for (int i=0; i<words && !done; ++i) {
        uint bits=masks[tile*words+i];
        while (bits) {
            int j=3*(i*32+ctz(bits));
            bits &= bits-1;
            float2 delta=float2(x,y)-rows[j].xy;
            float4 conic=rows[j+1];
            float power=-.5f*(conic.x*delta.x*delta.x+conic.z*delta.y*delta.y)
                        -conic.y*delta.x*delta.y;
            float alpha=min(.99f,conic.w*exp(min(power,0.f)));
            if (alpha<1.f/255.f) continue;
            float next=remain*(1-alpha);
            if (next<.0001f) {done=true; break;}
            rgb+=remain*alpha*rows[j+2].xyz;
            remain=next;
        }
    }
    rgb+=remain*float3(bg[0],bg[1],bg[2]);
    int p=(y*w+x)*3;
    out[p]=rgb.x; out[p+1]=rgb.y; out[p+2]=rgb.z;
}
