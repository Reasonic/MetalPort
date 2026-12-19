// Two adjacent Q5_K groups share their low-bit bytes. Unpack them together
// before the barrier and feed a single K=64 slice to the tensor unit.
if (is_same<T1, float>::value && is_same<block_q, block_q5_K>::value &&
        K >= 512 && M >= 128 && N >= 256) {
    static_assert(NRA == 64 && NUM_THREADS == 128, "Expected two threads per weight row");
    static_assert(alignof(block_q5_K) >= 4, "Expected aligned Q5_K blocks");
    const int r = min(ra + int(tiitg/2), M - 1);
    const device block_q5_K * row = (const device block_q5_K *)(srcA + args.nb01*r + offset0);
    const int offset = int(tiitg%2)*16;
    const int pos = (tiitg/2)*64 + offset;
    // Valid Q5_K rows contain whole 256-element blocks.
    for (int k = 0; k < K; k += 64) {
        const device block_q5_K * p = row + k/256;
        const device uint * low = (const device uint *)(p->qs + (k%256)/2 + offset);
        const device uint * high = (const device uint *)(p->qh + offset);
        SA_4x4 tiles[2];
        FOR_UNROLL (short part = 0; part < 2; ++part) {
            const int group = k/32%8 + part;
            const uchar2 factors = get_scale_min_k4_just2(group & ~1, part, p->scales);
            const float gain = float(p->d)*factors.x;
            const float bias = float(p->dmin)*factors.y;
            FOR_UNROLL (short v = 0; v < 4; ++v) {
                const uint lo = (low[v] >> (4*part)) & 0x0f0f0f0fu;
                const uint hi = (high[v] >> group) & 0x01010101u;
                const float4 codes = float4(as_type<uchar4>(lo | (hi << 4)));
                tiles[part][v] = vec<SA, 4>(gain*codes - bias);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup SA_4x4 *)(sa + pos) = tiles[0];
        *(threadgroup SA_4x4 *)(sa + pos + 32) = tiles[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto weights = tensor(sa, dextents<int, 2>(64, NRA));
        auto inputs = tensor(ptrB + k + uint64_t(rb)*strideB,
            dextents<int, 2>(64, N - rb), array<int, 2>({1, strideB}));
        mm.run(inputs, weights, cT);
    }
}
