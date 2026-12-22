// One SIMD group per projection. Use the original IQ4 dot order and
// communicate only the resulting FP32 values through threadgroup memory.
kernel void kernel_mp_short_swiglu(
        constant ggml_metal_kargs_mul_mv_id & a,
        device const char * gate,
        device const char * input,
        device float * output,
        device const char * ids,
        device const char * up,
        threadgroup float * scratch [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint rows = MP_SHORT_ROWS;
    const uint slot = group.z;
    const int expert = ((device const int *)(ids+(slot/8)*a.nbi1))[slot%8];
    const uint first = group.x*rows*MP_SHORT_BATCH;
    if (expert < 0) {
        if (sg == 0 && lane < rows*MP_SHORT_BATCH)
            output[ulong(slot)*a.ne0 + first+lane] = 0;
        return;
    }
    uint dest = slot;
    uint row = first;
#if MP_SHORT_BATCH == 2
    const uint part = sg/2;
    const int candidate = ((device const int *)(ids+(lane/8)*a.nbi1))[lane%8];
    const uint mask = simd_sum(candidate == expert ? 1u << lane : 0u);
    const uint bit = 1u << slot;
    const uint earlier = mask & (bit-1u);
    const uint later = mask & ~(bit | (bit-1u));
    const bool odd = popcount(earlier)%2;
    const bool match = odd || later != 0;
    row += (match ? uint(odd) : part)*rows;
    if (part && match) dest = odd ? 31u-clz(earlier) : ctz(later);
#endif
    const ulong base = expert*a.nb02 + row*a.nb01;
    const device float * y = (device const float *)(input + (dest/8)*a.nb12);
    if (sg == 0) scratch[lane] = kvalues_iq4nl_f[lane%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * result = scratch + 32 + (sg/2)*2*rows;
    const device block_iq4_xs * weights = (device const block_iq4_xs *)(((sg&1) ? up : gate) + base);
    mp_short_product<rows>(a, weights, y, scratch, result+(sg%2)*rows, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((sg&1) == 0 && lane < rows) {
        const float g = result[lane];
        output[ulong(dest)*a.ne0 + row + lane] = (g/(1.0f + exp(-g)))*result[rows+lane];
    }
}
