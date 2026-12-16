#include <metal_stdlib>
using namespace metal;

// Each active slot has exactly one writer, checked at the host boundary.
kernel void scatter_pages(device T *keys, device T *values,
        device const T *src_k, device const T *src_v, device const long *slots,
        constant uint &ko, constant uint &vo, constant uint &heads, constant uint &dim,
        constant uint &width, constant uint &flash, uint i [[thread_position_in_grid]]) {
    constexpr uint pack = 16 / sizeof(T);
    uint stride = heads * dim;
    long slot = slots[i / stride];
    if (slot < 0) return;
    uint within = i % stride;
    uint page = uint(slot) / width;
    uint pos = uint(slot) % width;
    uint base = page * width * stride;
    uint k = base + (within / pack * width + pos) * pack + within % pack;
    uint v = base + within * width + pos;
    uint flat = uint(slot) * stride + within;
    keys[ko + (flash ? flat : k)] = src_k[i];
    values[vo + (flash ? flat : v)] = src_v[i];
}

// One 128-thread group per sequence and query head. Read physical pages
// directly. The last page has no valid elements beyond the logical length.
kernel void decode_pages(device T *out, device const T *q, device const T *keys,
        device const T *values, device const int *table, device const int *sizes,
        device const float *slopes, constant uint &ko, constant uint &vo,
        constant uint &heads, constant uint &kv_heads, constant uint &dim,
        constant uint &width, constant uint &pitch, constant uint &alibi,
        constant float &scale, constant uint &parts, device float *sums,
        device float *peaks, device T *single_out, uint slot [[threadgroup_position_in_grid]],
        uint i [[thread_index_in_threadgroup]]) {
    constexpr uint pack = 16 / sizeof(T);
    threadgroup float logits[2048];
    threadgroup float partial[4];
    uint lane = i % 32;
    uint row = parts ? slot/parts : slot;
    uint first = parts ? (slot%parts)*512 : 0;
    uint seq = row / heads;
    uint head = row % heads;
    uint kv = head / (heads / kv_heads);
    uint length = uint(sizes[seq]);
    if (first>=length) return; // group-uniform, inactive scratch is untouched
    uint n = parts ? min(512u,length-first) : length;
    for (uint t=i/32; t<n; t+=4) {
        uint page = uint(table[seq*pitch+(first+t)/width]);
        uint base = ko+(page*kv_heads+kv)*dim*width;
        float s = 0.f;
        for (uint j=lane; j<dim; j+=32) {
            uint idx = base + (j/pack*width+t%width)*pack+j%pack;
            s = fma(float(q[row*dim+j]), float(keys[idx]), s);
        }
        float score = simd_sum(s)*scale;
        if (alibi) score += slopes[head]*float(int(first+t)+1-int(length));
        if (lane==0) logits[t]=score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak = -INFINITY;
    for (uint t=i; t<n; t+=128) peak=max(peak,logits[t]);
    peak=simd_max(peak);
    if (lane==0) partial[i/32]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=simd_max(lane<4 ? partial[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=0.f;
    for (uint t=i; t<n; t+=128) {
        float v=precise::exp(logits[t]-peak);
        logits[t]=v;
        sum+=v;
    }
    sum=simd_sum(sum);
    if (lane==0) partial[i/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=simd_sum(lane<4 ? partial[lane] : 0.f);
    if (parts && i==0) {
        peaks[slot]=peak;
        sums[slot]=total;
    }
    float inverse=1.f/(total+1.e-6f);
    for (uint t=i; t<n; t+=128) logits[t]=float(T(logits[t]*inverse));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=i; j<dim; j+=128) {
        float result=0.f;
        for (uint t=0; t<n; t+=width) {
            uint page=uint(table[seq*pitch+(first+t)/width]);
            uint start=vo+((page*kv_heads+kv)*dim+j)*width;
            for (uint s=0; s<min(width,n-t); s++)
                result=fma(logits[t+s],float(values[start+s]),result);
        }
        out[slot*dim+j]=T(result);
        if (parts==1) single_out[row*dim+j]=T(result);
    }
}

// Combine independently normalized partitions in the global logit scale.
kernel void merge_pages(device T *out, device const T *tmp, device const float *sums,
        device const float *peaks, device const int *sizes, constant uint &heads,
        constant uint &dim, constant uint &parts, uint row [[threadgroup_position_in_grid]],
        uint i [[thread_index_in_threadgroup]]) {
    uint count=(uint(sizes[row/heads])+511)/512;
    uint offset=row*parts;
    if (count==1) {
        for (uint j=i; j<dim; j+=128) out[row*dim+j]=tmp[offset*dim+j];
        return;
    }
    float peak=-INFINITY;
    for (uint p=0; p<count; p++) peak=max(peak,peaks[offset+p]);
    float total=0.f;
    for (uint p=0; p<count; p++)
        total+=sums[offset+p]*precise::exp(peaks[offset+p]-peak);
    float inv=1.f/(total+1.e-6f);
    for (uint j=i; j<dim; j+=128) {
        float result=0.f;
        for (uint p=0; p<count; p++) {
            float weight=sums[offset+p]*precise::exp(peaks[offset+p]-peak);
            result+=float(tmp[(offset+p)*dim+j])*weight*inv;
        }
        out[row*dim+j]=T(result);
    }
}
