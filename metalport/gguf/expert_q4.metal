// Preserve the original half division on high nibbles. Shifting the data
// down instead can change results for very small block scales.
if (is_same<block_q, block_q4_K>::value) {
    static_assert(alignof(block_q4_K) >= 4, "Expected aligned Q4_K blocks");
    const device block_q4_K * p = (const device block_q4_K *)src + k/256;
    const int group = k/32%8;
    const uchar2 sc = get_scale_min_k4_just2(group & ~1, group & 1, p->scales);
    const float d = (group & 1) ? p->d / 16.h : p->d;
    const float gain = d*sc.x;
    const float bias = float(p->dmin)*sc.y;
    const uint mask = (group & 1) ? 0xf0f0f0f0u : 0x0f0f0f0fu;
    const device uint * words = (const device uint *)(p->qs + 32*(group/2) + 16*(tiitg%2));
    FOR_UNROLL (short v = 0; v < 4; ++v) {
        pack[v] = vec<S0, 4>(gain*float4(as_type<uchar4>(words[v] & mask)) - bias);
    }
} else {
    dequantize_func(src + k/256, (k%256)/16 + tiitg%2, pack);
}
