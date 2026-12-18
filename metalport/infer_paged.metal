#include <metal_stdlib>
using namespace metal;

#if COMPENSATE || MASK_BITS == 32
// Keep the low bits of a dot product until after softmax centering.
// Reassociation would discard the rounding error recovered by TwoSum.
#pragma METAL fp math_mode(safe)
inline float2 add_term(float2 acc, float x) {
    float sum=acc.x+x;
    float v=sum-acc.x;
    float error=(acc.x-(sum-v))+(x-v);
    return float2(sum,acc.y+error);
}
#endif

#if MASK_BITS == 32
inline bool visible(device const float *mask, uint i) {
    return mask[i] != -INFINITY;
}
#elif MASK_BITS
inline bool visible(device const uchar *mask, uint i) {
#if MASK_BITS == 1
    return (mask[i >> 3] & (1u << (i & 7u))) != 0;
#else
    return mask[i] != 0;
#endif
}
#endif

#if SPLIT || DENSE
#define CAPACITY 128
#else
#define CAPACITY 4096
#endif

// One 128-thread group per query, head and key interval. The CSR index is
// validated once at plan time. Keys and values stay in physical page order.
kernel void batch_read(device const T *query, device const T *keys, device const T *values,
#if SPLIT
        device float *partials, constant uint &parts, constant uint &first_row,
#elif DENSE
        device T *out,
#else
        device T *out, device float *lse,
#endif
#if !DENSE
        device const int *pages, device const int *requests,
#endif
#if MASK_BITS == 32
        device const float *mask,
#elif MASK_BITS
        device const uchar *mask,
#endif
#if DENSE && !MP_CACHE
        constant uint &ko, constant uint &vo, constant uint &heads, constant uint &groups,
        constant uint &width, constant uint &size, constant float &scale,
        constant uint &queries, constant uint &mb, constant uint &mh, constant uint &mq,
        constant uint &key_width, constant uint &kb, constant uint &kh, constant uint &kn,
        constant uint &vb, constant uint &vh, constant uint &vn
#else
        constant uint &ko, constant uint &vo, constant uint &planes, constant uint &heads,
        constant uint &groups, constant uint &width, constant uint &size, constant uint &hnd,
        constant uint &window, constant float &scale, constant float &cap,
#if DENSE
        constant uint &queries, constant uint &mb, constant uint &mh, constant uint &mq,
        constant uint &key_width, constant uint &value_hnd
#endif
#endif
#if DENSE
#if MP_CACHE
        , device const int *mapping, device const T *new_keys, device const T *new_vals
#endif
#if CUSTOM
        MP_DECL
#endif
        ,
#endif
        uint slot [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float score[CAPACITY];
    threadgroup float scratch[4];
#if COMPENSATE
    threadgroup bfloat residual[CAPACITY];
#endif
#if SPLIT
    uint row=first_row+slot/parts, first=(slot%parts)*CAPACITY;
    uint dst=slot*(width+3);
#else
    uint row=slot;
#endif
#if DENSE
    uint head=row/queries, batch=head/heads, group=(head%heads)/(heads/groups);
    uint length=size, origin=batch*mb+(head%heads)*mh+(row%queries)*mq;
#if MP_PAD_ROWS
    // Suffix-aligned query validity is shared by every lane of this group.
    if (!visible(mask,origin+size-queries+row%queries)) {
        for(uint j=lane;j<width;j+=128) out[row*width+j]=T(0.f);
        return;
    }
#endif
#else
    uint key_width=width, value_hnd=hnd;
    uint batch=row/heads, group=(row%heads)/(heads/groups);
#if MASK_BITS
    uint meta=batch*3, origin=uint(requests[meta+2]);
#else
    uint meta=batch*2;
#endif
    uint offset=uint(requests[meta]), length=uint(requests[meta+1]);
#endif
#if CUSTOM
    int qindex=int(row%queries);
#if MP_CACHE || MP_SUFFIX_QUERY
    qindex+=int(size)-int(queries);
#endif
#endif
#if DENSE && !MP_CACHE
    const float cap=0.f;
    uint count=length, start=0;
#else
    uint count=min(length,window), start=length-count;
#endif
#if SPLIT
    if(first>=count) return;
    start+=first;
    count=min(count-first,uint(CAPACITY));
#endif
    uint vec=lane%32, simd=lane/32;
    for (uint t=simd;t<count;t+=4) {
        uint pos=start+t;
#if CUSTOM
        if (!mp_visible(int(batch),int(head%heads),qindex,int(pos) MP_PASS)) {
            if(vec==0) {
                score[t]=-INFINITY;
#if COMPENSATE
                residual[t]=bfloat(0.f);
#endif
            }
            continue;
        }
#endif
#if MASK_BITS
        // The entire SIMD group sees the same logical key position.
        if (!visible(mask,origin+pos)) {
            if(vec==0) {
                score[t]=-INFINITY;
#if COMPENSATE
                residual[t]=bfloat(0.f);
#endif
            }
            continue;
        }
#endif
#if MP_CACHE
        uint old_count=uint(mapping[0]),page_size=uint(mapping[1]);
        bool fresh=pos>=old_count;
#if MP_STRIDED_CACHE
        uint physical=pos+uint(mapping[10]);
        uint base=fresh ? ((pos-old_count)*groups+group)*key_width :
            ko+uint(mapping[11+physical/page_size])*uint(mapping[2])+
            (physical%page_size)*uint(mapping[3])+group*uint(mapping[4]);
        uint key_step=fresh ? 1u : uint(mapping[5]);
#else
        uint physical=pos+uint(mapping[2]);
        uint token=fresh ? pos-old_count : uint(mapping[3+physical/page_size])*page_size+physical%page_size;
        uint base=(fresh ? 0u : ko)+(token*groups+group)*key_width;
#endif
        device const T *key_source=fresh ? new_keys : keys;
#else
#if DENSE
        uint base=ko+batch*kb+group*kh+pos*kn;
#else
        uint page=uint(pages[offset+pos/size]);
        uint idx=hnd ? group*size+pos%size : (pos%size)*groups+group;
        uint base=ko+(page*planes*size*groups+idx)*key_width;
#endif
        device const T *key_source=keys;
#endif
#if !MP_STRIDED_CACHE
        constexpr uint key_step=1u;
#endif
#if MP_STABLE_EDGE && !COMPENSATE
        float bias=0.f;
#if MASK_BITS == 32
        bias=mask[origin+pos];
#endif
        float z=mp_dot_score(query+row*key_width,key_source+base,key_width,key_step,vec,scale,bias);
        if(vec==0) score[t]=isfinite(bias) ? z : INFINITY;
#elif COMPENSATE
        // Each finite BF16 product fits the FP32 significand. The
        // intermediate sums can still lose small terms to cancellation.
        float2 dot=0.f;
        for (uint j=vec;j<key_width;j+=32)
            dot=add_term(dot,float(query[row*key_width+j])*float(key_source[base+j*key_step]));
        for (ushort stride=16;stride;stride>>=1) {
            float2 rhs=simd_shuffle_xor(dot,stride);
            dot=add_term(dot,rhs.x);
            dot.y+=rhs.y;
        }
        if (vec==0) {
            float z=dot.x*scale;
            float correction=fma(dot.x,scale,-z)+dot.y*scale;
            float2 scaled=add_term(float2(z,0.f),correction);
#if MASK_BITS == 32 && !MP_POST_BIAS
            float bias=mask[origin+pos];
            scaled=isfinite(bias) ? add_term(scaled,bias) : float2(INFINITY,0.f);
#endif
            score[t]=cap>0.f ? cap*precise::tanh(scaled.x/cap) : scaled.x;
            residual[t]=bfloat(cap>0.f ? 0.f : scaled.y);
        }
#else
        float dot=0.f;
        for (uint j=vec;j<key_width;j+=32)
            dot=fma(float(query[row*key_width+j]),float(key_source[base+j*key_step]),dot);
        float z=simd_sum(dot)*scale;
#if MASK_BITS == 32 && !MP_POST_BIAS
        float bias=mask[origin+pos];
        z=isfinite(bias) ? z+bias : INFINITY;
#endif
        if (vec==0) score[t]=cap>0.f ? cap*precise::tanh(z/cap) : z;
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if CUSTOM
    if (lane<count) {
        float z=score[lane];
        if(z!=-INFINITY) {
            score[lane]=mp_modify(z,int(batch),int(head%heads),qindex,int(start+lane) MP_PASS);
#if MASK_BITS == 32 && MP_POST_BIAS
            // Softcapping transforms QK only. Keep finite padding sentinels hidden.
            score[lane]+=mask[origin+start+lane];
#endif
        }
#if COMPENSATE
        residual[lane]=bfloat(0.f);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    float high=-INFINITY;
    for(uint t=lane;t<count;t+=128) high=max(high,score[t]);
    high=simd_max(high);
    if(vec==0) scratch[simd]=high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    high=simd_max(vec<4 ? scratch[vec] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if MASK_BITS || CUSTOM
    // All lanes have the same maximum after the group reduction.
    if (high == -INFINITY) {
#if SPLIT
        if(lane==0) {
            partials[dst]=-INFINITY;
            partials[dst+1]=0.f;
            partials[dst+2]=0.f;
        }
        for(uint j=lane;j<width;j+=128) partials[dst+3+j]=0.f;
#else
#if !DENSE
        if(lane==0) lse[row]=-INFINITY;
#endif
#if MP_RAW_SOFTMAX
        // An explicit torch.softmax of all -inf has NaN weights.
        for(uint j=lane;j<width;j+=128) out[row*width+j]=T(NAN);
#else
        for(uint j=lane;j<width;j+=128) out[row*width+j]=T(0.f);
#endif
#endif
        return;
    }
#endif
#if COMPENSATE
    // A shared large offset can put even a low part outside exp's
    // representable range. Center the corrected scores as well.
    float shift=0.f;
    if (abs(high)>=1048576.f) {
        shift=-INFINITY;
        for(uint t=lane;t<count;t+=128)
            shift=max(shift,(score[t]-high)+float(residual[t]));
        shift=simd_max(shift);
        if(vec==0) scratch[simd]=shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        shift=simd_max(vec<4 ? scratch[vec] : -INFINITY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
    float total=0.f;
    for(uint t=lane;t<count;t+=128) {
        float centered=score[t]-high;
#if COMPENSATE
        centered=(centered+float(residual[t]))-shift;
#endif
        float weight=precise::exp(centered);
        score[t]=weight;
        total+=weight;
    }
    total=simd_sum(total);
    if(vec==0) scratch[simd]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total=simd_sum(vec<4 ? scratch[vec] : 0.f);
    if(lane==0) {
#if SPLIT
        partials[dst]=high;
#if COMPENSATE
        partials[dst+1]=shift;
#else
        partials[dst+1]=0.f;
#endif
        partials[dst+2]=total;
#elif !DENSE
        float normalizer=precise::log(total);
#if COMPENSATE
        normalizer+=shift;
#endif
        lse[row]=(high+normalizer)*1.4426950408889634f;
#endif
    }
    for(uint j=lane;j<width;j+=128) {
        float acc=0.f;
        for(uint t=0;t<count;) {
            uint pos=start+t;
#if MP_CACHE
            uint old_count=uint(mapping[0]),page_size=uint(mapping[1]);
            bool fresh=pos>=old_count;
#if MP_STRIDED_CACHE
            uint physical=pos+uint(mapping[10]);
#else
            uint physical=pos+uint(mapping[2]);
#endif
            uint stop=fresh ? count-t : min(min(count-t,page_size-physical%page_size),old_count-pos);
            device const T *value_source=fresh ? new_vals : values;
#if MP_STRIDED_CACHE
            uint base=fresh ? ((pos-old_count)*groups+group)*width+j :
                vo+uint(mapping[11+physical/page_size])*uint(mapping[6])+
                (physical%page_size)*uint(mapping[7])+group*uint(mapping[8])+j*uint(mapping[9]);
#else
            uint token=fresh ? pos-old_count : uint(mapping[3+physical/page_size])*page_size+physical%page_size;
            uint base=(fresh ? 0u : vo)+(token*groups+group)*width+j;
#endif
#else
#if DENSE
            uint base=vo+batch*vb+group*vh+pos*vn+j;
            uint stop=count-t;
#else
            uint page=uint(pages[offset+pos/size]);
            uint idx=value_hnd ? group*size+pos%size : (pos%size)*groups+group;
            uint stop=min(count-t,size-pos%size);
            uint base=vo+(page*planes*size*groups+idx)*width+j;
#endif
            device const T *value_source=values;
#endif
#if MP_STRIDED_CACHE
            uint step=fresh ? groups*width : uint(mapping[7]);
#elif DENSE && !MP_CACHE
            uint step=vn;
#else
            uint step=value_hnd ? width : groups*width;
#endif
            for(uint r=0;r<stop;r++) {
#if MASK_BITS
                if(!visible(mask,origin+pos+r)) continue;
#endif
                acc=fma(score[t+r],float(value_source[base+r*step]),acc);
            }
            t+=stop;
        }
#if SPLIT
        partials[dst+3+j]=acc;
#else
        out[row*width+j]=T(acc/total);
#endif
    }
}

#if SPLIT
// Keep partial numerators, denominators and both center components in
// FP32. Round once after rescaling every interval to the same maximum.
kernel void merge_intervals(device const float *partials, device T *out,
#if MP_STATS
        device float *stats,
#endif
#if !DENSE
        device float *lse, device const int *requests, constant uint &heads,
#endif
        constant uint &width, constant uint &window, constant uint &parts,
        constant uint &first_row, uint local_row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint row=first_row+local_row;
#if WIDE
    threadgroup float factors[256];
#else
    threadgroup float factors[32];
#endif
#if DENSE
    uint n=parts;
#else
    uint length=min(window,uint(requests[(row/heads)*2+1]));
    uint n=(length+CAPACITY-1)/CAPACITY;
#endif
    uint base=local_row*parts*(width+3);
    uint i=lane%32, p=base+i*(width+3);
    // Inactive intervals in a ragged batch have no initialized partials.
#if WIDE
    // Each SIMD group merges up to eight intervals per lane. Only the
    // first group publishes factors. All groups compute the same total.
    float peak=-INFINITY;
    for(uint t=i;t<n;t+=32) peak=max(peak,partials[base+t*(width+3)]);
#else
    float peak=i<n ? partials[p] : -INFINITY;
#endif
    float high=simd_max(peak);
#if MASK_BITS || CUSTOM
    if(high==-INFINITY) {
#if MP_STATS == 2
        if(lane==0){ stats[3*row]=-INFINITY; stats[3*row+1]=-INFINITY; stats[3*row+2]=0.f; }
#elif MP_STATS
        if(lane==0){ stats[2*row]=-INFINITY; stats[2*row+1]=-INFINITY; }
#endif
#if MP_RAW_SOFTMAX
        // An explicit torch.softmax of all -inf has NaN weights.
        for(uint j=lane;j<width;j+=128) out[row*width+j]=T(NAN);
#else
        for(uint j=lane;j<width;j+=128) out[row*width+j]=T(0.f);
#endif
        return;
    }
#endif
#if WIDE
    float delta=-INFINITY;
    for(uint t=i;t<n;t+=32) {
        uint a=base+t*(width+3);
        delta=max(delta,(partials[a]-high)+partials[a+1]);
    }
    float shift=simd_max(delta);
    float total=0.f;
    for(uint t=i;t<n;t+=32) {
        uint a=base+t*(width+3);
        float factor=precise::exp(((partials[a]-high)+partials[a+1])-shift);
        total+=factor*partials[a+2];
        if(lane<32) factors[t]=factor;
    }
    total=simd_sum(total);
#else
    float delta=i<n ? (peak-high)+partials[p+1] : -INFINITY;
    float shift=simd_max(delta);
    float factor=precise::exp(delta-shift);
    float total=simd_sum(i<n ? factor*partials[p+2] : 0.f);
    if(lane<n) factors[lane]=factor;
#endif
#if MP_STATS == 2
    // Keep the normalization separate so a large common offset cannot erase it.
    if(lane==0){
        stats[3*row]=high+(shift+precise::log(total));
        stats[3*row+1]=high+shift;
        stats[3*row+2]=1.f/total;
    }
#elif MP_STATS
    if(lane==0){ stats[2*row]=high+(shift+precise::log(total)); stats[2*row+1]=high+shift; }
#endif
#if !DENSE
    if(lane==0) lse[row]=(high+(shift+precise::log(total)))*1.4426950408889634f;
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=lane;j<width;j+=128) {
        float acc=0.f;
        for(uint t=0;t<n;t++)
            acc=fma(factors[t],partials[base+t*(width+3)+3+j],acc);
        out[row*width+j]=T(acc/total);
    }
}
#endif
