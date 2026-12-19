#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#if MP_SECOND
#define MP_JET_DECL , float mp_u, device const float *mp_seeds
#define MP_JET_PASS , ds[t], seeds
#else
#define MP_JET_DECL
#define MP_JET_PASS
#endif
// MP_PROGRAM

// The same scalar program and guarded lookups as the streaming kernels.
// Here a thread maps one materialized logit. MPS performs the reductions.
kernel void map_scores(device const float *scores, device float *out,
        constant uint &heads, constant uint &queries, constant uint &keys,
#if MP_BACKWARD
        device const float *upstream,
#if MP_SCATTER
        device int *locations,
#endif
#if MP_SECOND
        device const float *ds, device const float *seeds, device float *tangent,
#endif
#endif
        uint t [[thread_position_in_grid]] MP_DECL) {
    uint row=t/keys;
    int j=int(t%keys), i=int(row%queries);
    int h=int((row/queries)%heads), b=int(row/(queries*heads));
    float s=scores[t];
    if (s==-INFINITY || !mp_visible(b,h,i,j MP_PASS)) {
#if MP_BACKWARD
        out[t]=0.f;
#if MP_SCATTER
        locations[t]=0;
#endif
#if MP_SECOND && MP_CAPTURE < 0
        tangent[t]=0.f;
#endif
#else
        out[t]=-INFINITY;
#endif
        return;
    }
#if MP_BACKWARD
    int address=0;
    float4 pair=mp_dual(s,b,h,i,j,address MP_JET_PASS MP_PASS);
#if MP_SCATTER
    locations[t]=address;
#endif
#if MP_SECOND
    out[t]=pair.x==-INFINITY ? 0.f : pair.w*upstream[t];
#if MP_CAPTURE < 0
    tangent[t]=pair.x==-INFINITY ? 0.f : pair.z;
#endif
#else
    out[t]=pair.x==-INFINITY ? 0.f : pair.y*upstream[t];
#endif
#else
    out[t]=mp_modify(s,b,h,i,j MP_PASS);
#endif
}
