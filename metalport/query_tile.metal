// Share a 128-key interval across short queries. The merge reads the same
// (head, query, interval) partials as batch_read. Each query retains its
// original dot, reduction, compensation and accumulation order.
#if MP_APPEND
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
// Match the public rotary path, including the rounding back to T.
inline T rotated(device const T *src, device const float *cs, device const float *sn,
                 uint pos, uint j, uint interleaved) {
    uint i=interleaved ? j/2 : j%(KEY_DIM/2);
    uint a=interleaved ? 2*i : i, b=interleaved ? a+1 : i+KEY_DIM/2;
    float x=float(src[a]), y=float(src[b]);
    float c=cs[pos*(KEY_DIM/2)+i], s=sn[pos*(KEY_DIM/2)+i];
    return T(j==a ? x*c-y*s : x*s+y*c);
}
#endif
kernel void query_tile(device const T *query,
#if MP_APPEND
        device T *keys, device T *values,
#else
        device const T *keys, device const T *values,
#endif
        device float *partials, constant uint &parts, constant uint &first_row,
#if MASK_BITS == 8
        device const uchar *mask,
#endif
        constant uint &ko, constant uint &vo, constant uint &heads, constant uint &groups,
        constant uint &width, constant uint &size, constant float &scale,
        constant uint &queries, constant uint &mb, constant uint &mh, constant uint &mq,
        constant uint &key_width, constant uint &kb, constant uint &kh, constant uint &kn,
        constant uint &vb, constant uint &vh, constant uint &vn,
#if MP_APPEND
        device const T *new_k, device const T *new_v,
        device const float *cs, device const float *sn, constant uint &interleaved,
#endif
        uint slot [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float scores[Q_COUNT][128];
    threadgroup float scratch[4];
#if COMPENSATE
    threadgroup bfloat low[Q_COUNT][128];
#endif
    uint first=(slot%parts)*128, count=min(128u,size-first);
    uint head=first_row/Q_COUNT+slot/parts, batch=head/heads, group=(head%heads)/(heads/groups);
    uint origin=batch*mb+(head%heads)*mh+first;
    uint simd=lane/32, vec=lane%32;
    uint dst=(slot/parts*Q_COUNT*parts+slot%parts)*(VALUE_DIM+3);
    uint kbase=ko+batch*kb+group*kh+first*kn;
    uint vbase=vo+batch*vb+group*vh+first*vn;
    float q[Q_COUNT][KEY_DIM/32];
    #pragma unroll
    for(uint r=0;r<Q_COUNT;r++)
        for(uint j=0;j<KEY_DIM/32;j++)
#if MP_APPEND
            q[r][j]=float(rotated(query+(head*Q_COUNT+r)*KEY_DIM,cs,sn,size-1,j*32+vec,interleaved));
#else
            q[r][j]=float(query[(head*Q_COUNT+r)*KEY_DIM+j*32+vec]);
#endif
    for(uint t=simd;t<count;t+=4) {
        float k[KEY_DIM/32];
        uint pos=kbase+t*kn;
        for(uint j=0;j<KEY_DIM/32;j++) {
#if MP_APPEND
            if(first+t==size-1) {
                k[j]=float(rotated(new_k+group*KEY_DIM,cs,sn,size-1,j*32+vec,interleaved));
                continue;
            }
#endif
            k[j]=float(keys[pos+j*32+vec]);
        }
        #pragma unroll
        for(uint r=0;r<Q_COUNT;r++) {
#if COMPENSATE
            float2 dot=0.f;
            for(uint j=0;j<KEY_DIM/32;j++) dot=add_term(dot,q[r][j]*k[j]);
            for(ushort stride=16;stride;stride>>=1) {
                float2 rhs=simd_shuffle_xor(dot,stride);
                dot=add_term(dot,rhs.x);
                dot.y+=rhs.y;
            }
            float z=dot.x*scale;
            float2 scaled=add_term(float2(z,0.f),fma(dot.x,scale,-z)+dot.y*scale);
#else
            float dot=0.f;
            for(uint j=0;j<KEY_DIM/32;j++) dot=fma(q[r][j],k[j],dot);
            float2 scaled=float2(simd_sum(dot)*scale,0.f);
#endif
            if(vec==0) {
#if MASK_BITS == 8
                if(!mask[origin+r*mq+t]) scaled=float2(-INFINITY,0.f);
#endif
                scores[r][t]=scaled.x;
#if COMPENSATE
                low[r][t]=bfloat(scaled.y);
#endif
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint r=0;r<Q_COUNT;r++) {
        float s=lane<count ? scores[r][lane] : -INFINITY;
        float high=simd_max(s);
        if(!vec) scratch[simd]=high;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        high=simd_max(vec<4 ? scratch[vec] : -INFINITY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float shift=0.f;
        float diff=high==-INFINITY ? -INFINITY : s-high;
#if COMPENSATE
        if(lane<count) diff+=float(low[r][lane]);
        if(high!=-INFINITY && abs(high)>=1048576.f) {
            shift=simd_max(diff);
            if(!vec) scratch[simd]=shift;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            shift=simd_max(vec<4 ? scratch[vec] : -INFINITY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
        float weight=precise::exp(diff-shift);
        scores[r][lane]=weight;
        float total=simd_sum(weight);
        if(!vec) scratch[simd]=total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total=simd_sum(vec<4 ? scratch[vec] : 0.f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane==0) {
            uint off=dst+r*parts*(VALUE_DIM+3);
            partials[off]=high;
            partials[off+1]=shift;
            partials[off+2]=total;
        }
    }
    if (lane>=VALUE_DIM) return;
    float acc[Q_COUNT]={};
#if MP_UNROLL_VALUES
    #pragma clang loop unroll_count(8)
#endif
    for(uint t=0;t<count;t++) {
#if MP_APPEND
        float val=first+t==size-1 ? float(new_v[group*VALUE_DIM+lane]) : float(values[vbase+t*vn+lane]);
#else
        float val=float(values[vbase+t*vn+lane]);
#endif
        #pragma unroll
        for(uint r=0;r<Q_COUNT;r++) {
#if MASK_BITS == 8
            if(!mask[origin+r*mq+t]) continue;
#endif
            acc[r]=fma(scores[r][t],val,acc[r]);
        }
    }
#if MP_APPEND
    // One tile owns each fresh KV head. Other tiles read only the immutable
    // prefix and the separate append inputs, never the slot being written.
    if(first+count==size && head%(heads/groups)==0) {
        keys[kbase+(count-1)*kn+lane]=rotated(new_k+group*KEY_DIM,cs,sn,size-1,lane,interleaved);
        values[vbase+(count-1)*vn+lane]=new_v[group*VALUE_DIM+lane];
    }
#endif
    for(uint r=0;r<Q_COUNT;r++) partials[dst+r*parts*(VALUE_DIM+3)+3+lane]=acc[r];
}
