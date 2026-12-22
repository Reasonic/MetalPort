// Each lane produces 16 adjacent weights. These formats contain only full
// 32-column K tiles. Keep device activations and the original FP32 accumulator.
if (is_same<T1, float>::value && (is_same<block_q, block_q5_K>::value ||
    is_same<block_q, block_q8_0>::value)) {
    static_assert(NRA == 64 && NUM_THREADS == 128 && N_MM_NK_TOTAL == 32,
                  "Expected a 64 by 32 weight tile");
    // Repeat the last valid weight row for inactive lanes. The existing
    // bounded output store discards these independent columns.
    const int r = min(ra + int(tiitg/2), M - 1);
    const device block_q * row = (const device block_q *)(srcA + args.nb01*r + offset0);
    for (int k = 0; k < K; k += 32) {
        SA_4x4 tile;
        if (is_same<block_q, block_q5_K>::value) {
            // Reassemble four 5-bit codes in parallel, one per byte.
            const device block_q5_K * weights = (const device block_q5_K *)row + k/256;
            const int group = k/32%8;
            const uchar2 factors = get_scale_min_k4_just2(group & ~1, group & 1, weights->scales);
            const float gain = float(weights->d)*factors.x;
            const float bias = float(weights->dmin)*factors.y;
            const int offset = int(tiitg%2)*16;
            static_assert(alignof(block_q5_K) >= 4, "Expected aligned Q5_K blocks");
            const device uint * low = (const device uint *)(weights->qs + 32*(group/2) + offset);
            const device uint * high = (const device uint *)(weights->qh + offset);
            FOR_UNROLL (short v = 0; v < 4; ++v) {
                const uint lo = (low[v] >> (4*(group & 1))) & 0x0f0f0f0fu;
                const uint hi = (high[v] >> group) & 0x01010101u;
                const float4 codes = float4(as_type<uchar4>(lo | (hi << 4)));
                tile[v] = vec<SA, 4>(gain*codes - bias);
            }
        } else {
            dequantize_func(row + k/(16*nl), (k/16)%nl + tiitg%2, tile);
        }

        // Unpack before waiting for the previous multiply to finish using sa.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup SA_4x4 *)(sa + 16*tiitg) = tile;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int extent = min(32, K - k);
        auto weights = tensor(sa, dextents<int, 2>(extent, NRA), array<int, 2>({1, 32}));
        auto inputs = tensor(ptrB + k + uint64_t(rb)*strideB,
            dextents<int, 2>(extent, N - rb), array<int, 2>({1, strideB}));
        mm.run(inputs, weights, cT);
    }
}
