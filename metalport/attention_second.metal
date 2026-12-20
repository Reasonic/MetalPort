// Directional derivative of a scalar score program's attention VJP.
// Appended to attention_grad.metal. Reuse its mask, score and reduction order.
#if BIAS_GRAD && MP_CAPTURE < 0
#define TANGENT_BIAS , device const float *ub
#define BIAS_DIRECTION ub[r*n+j]
#elif MP_CAPTURE >= 0 && MASK == 32
#define TANGENT_BIAS , device const float *ub
#define BIAS_DIRECTION ub[r*n+j]
#else
#define TANGENT_BIAS
#define BIAS_DIRECTION 0.f
#endif

#if MP_CAPTURE >= 0
#define WRITE_BIAS if (!lane) db[r*n+j]=d2s;
#elif BIAS_GRAD && MP_POST_BIAS
#define WRITE_BIAS if (!lane) db[r*n+j]=d2logit;
#elif BIAS_GRAD
#define WRITE_BIAS if (!lane) db[r*n+j]=d2s;
#else
#define WRITE_BIAS
#endif

// Pack dimensions to keep table gradients with six bound operands below
// the Metal argument limit. Table directions share a single flat buffer.
#define SECOND_ARGS MP_TENSORS, device const uint *dims, constant float &scale B_DECL ADDRESS_DECL M_DECL MP_DECL, device const float *uq, device const float *uk, \
    device const float *uv, device const float *out, device float *tout, \
    device float4 *info, device const float *dmax, device const float *seeds TANGENT_BIAS, MP_THREADS
#define DIMENSIONS uint heads=dims[0], groups=dims[1], m=dims[2], n=dims[3], \
    width=dims[4], values=dims[5], mb=dims[6], mh=dims[7], mq=dims[8];

#if MP_POST_BIAS
#define PRE_DIRECTION 0.f
#define POST_DIRECTION BIAS_DIRECTION
#else
#define PRE_DIRECTION BIAS_DIRECTION
#define POST_DIRECTION 0.f
#endif
#define DIRECTION \
    float a=dot_row(uq+r*width,k+t*width,width,lane); \
    float c=dot_row(q+r*width,uk+t*width,width,lane); \
    float raw_u=(a+c)*scale+PRE_DIRECTION; \
    SCORE \
    float p=precise::exp(logit-stats[r*3+1])*stats[r*3+2]; \
    float u=pair.z+POST_DIRECTION;

// Long key sequences amplify cancellation in the centered second
// derivative. Retain rounding residuals locally without score storage.
// The parent shader disables reassociation and implicit contraction.
inline void mp_accumulate(thread float &sum, thread float &error,
                          float x, float y, uint count) {
    if (count < 2048) {
        sum = fma(x,y,sum);
        return;
    }
    float value = fma(x,y,-error);
    float next = sum + value;
    error = (next - sum) - value;
    sum = next;
}

// For a direction U in logit space, P' = P * (U - E_P[U]).
// Keep only one tangent value vector and four scalars per row.
kernel void row_tangent(SECOND_ARGS) {
    DIMENSIONS
    uint r=row, b=r/(m*heads), h=(r/m)%heads, i=r%m;
    uint base=(b*groups+h/(heads/groups))*n;
    float acc[SLOTS]={}, residual[SLOTS]={};
    float mean=0.f, mean_error=0.f, peak_sum=0.f, ties=0.f;
    for(uint j=0;j<n;++j) {
        uint t=base+j;
        DIRECTION
        mp_accumulate(mean,mean_error,p,u,n);
        if(logit==stats[r*3+1]) { ties+=1.f; peak_sum+=u; }
        for(uint l=lane;l<values;l+=32) {
            float diff=v[t*values+l]-out[r*values+l];
            mp_accumulate(acc[l/32],residual[l/32],p,fma(u,diff,uv[t*values+l]),n);
        }
    }
    float correction=0.f;
    for(uint l=lane;l<values;l+=32) {
        tout[r*values+l]=acc[l/32];
        correction=fma(acc[l/32],dy[r*values+l],correction);
    }
    correction=simd_sum(correction);
    // The derivative of the tie weights is zero. Empty rows have zero tangent.
    if(!lane) {
        float count=stats[r*3+2]==0.f ? 1.f : ties;
        info[r]=float4(mean,count ? peak_sum/count : 0.f,count,correction);
    }
}

#define SECOND_EDGE \
    DIRECTION \
    float4 sums=info[r]; \
    float centered=dot_row(dy+r*values,v+t*values,values,lane)-delta[r]; \
    float dlogit=p*centered+(logit==stats[r*3+1] && sums.z>0.f ? dmax[r]/sums.z : 0.f); \
    float ds=dlogit*pair.y; \
    float tp=p*(u-sums.x); \
    float slope=dot_row(dy+r*values,uv+t*values,values,lane)-sums.w; \
    float d2logit=fma(tp,centered,p*slope); \
    float d2s=fma(d2logit,pair.y,dlogit*pair.w);

kernel void second_query(SECOND_ARGS) {
    DIMENSIONS
    uint r=row, b=r/(m*heads), h=(r/m)%heads, i=r%m;
    uint base=(b*groups+h/(heads/groups))*n;
    float acc[SLOTS]={}, residual[SLOTS]={};
    for(uint j=0;j<n;++j) {
        uint t=base+j;
#if BIAS_GRAD
        if (!lane) db[r*n+j]=0.f;
#if MP_SCATTER
        if (!lane) addresses[r*n+j]=0;
#endif
#endif
        SECOND_EDGE
        WRITE_BIAS
#if MP_SCATTER
        if (!lane) addresses[r*n+j]=address;
#endif
#if MP_CAPTURE < 0
        for(uint l=lane;l<width;l+=32) {
            mp_accumulate(acc[l/32],residual[l/32],scale*d2s,k[t*width+l],n);
            mp_accumulate(acc[l/32],residual[l/32],scale*ds,uk[t*width+l],n);
        }
#endif
    }
#if MP_CAPTURE < 0
    for(uint l=lane;l<width;l+=32) dq[r*width+l]=acc[l/32];
#endif
}

kernel void second_kv(SECOND_ARGS) {
    DIMENSIONS
    uint t=row, b=t/(n*groups), group=(t/n)%groups, j=t%n;
    uint ratio=heads/groups;
    float ak[SLOTS]={}, av[SLOTS]={};
    for(uint h=group*ratio;h<(group+1)*ratio;++h) {
        for(uint i=0;i<m;++i) {
            uint r=(b*heads+h)*m+i;
            SECOND_EDGE
            for(uint l=lane;l<width;l+=32) {
                ak[l/32]=fma(scale*d2s,q[r*width+l],ak[l/32]);
                ak[l/32]=fma(scale*ds,uq[r*width+l],ak[l/32]);
            }
            for(uint l=lane;l<values;l+=32)
                av[l/32]=fma(tp,dy[r*values+l],av[l/32]);
        }
    }
    for(uint l=lane;l<width;l+=32) dk[t*width+l]=ak[l/32];
    for(uint l=lane;l<values;l+=32) dv[t*values+l]=av[l/32];
}
