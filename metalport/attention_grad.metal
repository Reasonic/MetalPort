#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#if MP_SECOND
#define MP_JET_DECL , float mp_u, device const float *mp_seeds
#define MP_JET_PASS , raw_u, seeds
#else
#define MP_JET_DECL
#define MP_JET_PASS
#endif
// MP_PROGRAM

#if MASK == 8
#define M_DECL , device const uchar *mask
#elif MASK == 32
#define M_DECL , device const float *mask
#else
#define M_DECL
#endif
#if BIAS_GRAD
#define B_DECL , device float *db
#else
#define B_DECL
#endif
#if MP_SCATTER
#define ADDRESS_DECL , device int *addresses
#else
#define ADDRESS_DECL
#endif
#if MP_PEAK_GRAD
#define PEAK_DECL , device float *peak
#define PEAK_TERM + (logit==stats[r*3+1] ? peak[r] : 0.f)
#else
#define PEAK_DECL
#define PEAK_TERM
#endif
#define MP_TENSORS device const float *q, device const float *k, device const float *v, \
    device const float *dy, device const float *stats, device const float *delta, \
    device float *dq, device float *dk, device float *dv
#define MP_COMMON MP_TENSORS, constant uint &heads, constant uint &groups, constant uint &m, constant uint &n, \
    constant uint &width, constant uint &values, constant float &scale, \
    constant uint &mb, constant uint &mh, constant uint &mq PEAK_DECL B_DECL ADDRESS_DECL M_DECL MP_DECL
#define MP_THREADS uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
#define ARGUMENTS MP_COMMON, MP_THREADS

inline float dot_row(device const float *x, device const float *y, uint d, uint lane) {
    float a=0.f;
    for (uint i=lane;i<d;i+=32) a=fma(x[i],y[i],a);
    return simd_sum(a);
}

// The softmax correction and the per-key derivative need the same
// reduction order. When a row selects a single value, dp - delta should
// cancel exactly even if the products have very different magnitudes.
kernel void row_dot(device const float *dy, device const float *out,
                    device float *result, constant uint &width,
                    uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    float dot=dot_row(dy+row*width,out+row*width,width,lane);
    if (!lane) result[row]=dot;
}

// Recompute an edge from the saved maximum and inverse sum. No score matrix or
// cross-threadgroup atomics. The same visibility test runs in both passes.
#if MASK == 8
#define VALID if(!mask[b*mb+h*mh+i*mq+j]) continue;
#define BIAS 0.f
#elif MASK == 32
#define VALID if(mask[b*mb+h*mh+i*mq+j]==-INFINITY) continue;
#define BIAS mask[b*mb+h*mh+i*mq+j]
#else
#define VALID
#define BIAS 0.f
#endif

#if MP_POST_BIAS
// Softcapping applies to QK. The additive bias bypasses its derivative.
#define MP_PRE 0.f
#define MP_POST BIAS
#define MP_DB dlogit
#else
#define MP_PRE BIAS
#define MP_POST 0.f
#define MP_DB ds
#endif

#if MP_STABLE_EDGE
#define MP_RAW_SCORE mp_dot_score(q+r*width,k+t*width,width,1u,lane,scale,MP_PRE)
#else
#define MP_RAW_SCORE (dot_row(q+r*width,k+t*width,width,lane)*scale + MP_PRE)
#endif
#define SCORE \
    if (stats[r*3+2]==0.f || !mp_visible(b,h,i,j MP_PASS)) continue; \
    VALID \
    float score=MP_RAW_SCORE; \
    int address=0; \
    float4 pair=mp_dual(score,b,h,i,j,address MP_JET_PASS MP_PASS); \
    if (pair.x==-INFINITY) continue; \
    float logit=pair.x+MP_POST;
#define EDGE \
    SCORE \
    float prob=precise::exp(logit-stats[r*3+1])*stats[r*3+2]; \
    float dp=dot_row(dy+r*values,v+t*values,values,lane); \
    float dlogit=prob*(dp-delta[r]) PEAK_TERM; \
    float ds=dlogit*pair.y;

#if !MP_SECOND
#if MP_PEAK_GRAD && MP_CAPTURE < 0
// Share the derivative of amax equally over exact ties. Reuse the same
// visibility and score program as both gradient kernels. A negative count
// rejects any nonempty row whose recomputed maximum differs from forward.
kernel void peak_count(ARGUMENTS) {
    uint r=row, b=r/(m*heads), h=(r/m)%heads, i=r%m;
    uint base=(b*groups+h/(heads/groups))*n;
    float high=-INFINITY;
    uint ties=0;
    for(uint j=0;j<n;++j) {
        uint t=base+j;
        SCORE
        if(logit>high) { high=logit; ties=1; }
        else if(logit==high) ++ties;
    }
    if(!lane) {
        peak[r]=stats[r*3+2]==0.f ? 1.f :
                (high==stats[r*3+1] && isfinite(high) && ties ? float(ties) : -1.f);
    }
}
#endif

kernel void query_grad(ARGUMENTS) {
    uint r=row, b=r/(m*heads), h=(r/m)%heads, i=r%m;
    uint base=(b*groups+h/(heads/groups))*n;
    float acc[SLOTS]={};
    for(uint j=0;j<n;++j) {
        uint t=base+j;
#if BIAS_GRAD
        if(!lane) db[r*n+j]=0.f;
#if MP_SCATTER
        if(!lane) addresses[r*n+j]=0;
#endif
#endif
        EDGE
#if BIAS_GRAD
#if MP_CAPTURE < 0
        if(!lane) db[r*n+j]=MP_DB;
#else
        if(!lane) db[r*n+j]=ds;
#if MP_SCATTER
        if(!lane) addresses[r*n+j]=address;
#endif
#endif
#endif
#if MP_CAPTURE < 0
        for(uint l=lane;l<width;l+=32)
            acc[l/32]=fma(ds*scale,k[t*width+l],acc[l/32]);
#endif
    }
#if MP_CAPTURE < 0
    for(uint l=lane;l<width;l+=32) dq[r*width+l]=acc[l/32];
#endif
}

kernel void kv_grad(ARGUMENTS) {
    uint t=row, b=t/(n*groups), group=(t/n)%groups, j=t%n;
    uint ratio=heads/groups;
    float ak[SLOTS]={}, av[SLOTS]={};
    for(uint h=group*ratio;h<(group+1)*ratio;++h) {
        for(uint i=0;i<m;++i) {
            uint r=(b*heads+h)*m+i;
            EDGE
            for(uint l=lane;l<width;l+=32)
                ak[l/32]=fma(ds*scale,q[r*width+l],ak[l/32]);
            for(uint l=lane;l<values;l+=32)
                av[l/32]=fma(prob,dy[r*values+l],av[l/32]);
        }
    }
    for(uint l=lane;l<width;l+=32) dk[t*width+l]=ak[l/32];
    for(uint l=lane;l<values;l+=32) dv[t*values+l]=av[l/32];
}

#endif
