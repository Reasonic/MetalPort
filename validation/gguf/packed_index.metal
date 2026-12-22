// A packed mask has at most 65535 keys. With 256 threads, a lane's
// contiguous slice fits in eight 32-bit words. Preserve column order.
if (args.mp_packed && ntg.x == 256 && n <= 65535) {
    uint selected[8] = {};
    const device ushort * bits = (const device ushort *)pm;
    int count = 0;
    for (int col = r0; col < r1; col += 32) {
        uint mask_bits = 0;
        const int end = min(32, r1-col);
        int j = 0;
        for (; j + 4 <= end; j += 4) {
            const ushort4 v = ushort4(*(const device packed_ushort4 *)(bits+col+j));
            const ushort4 valid = select(ushort4(0), ushort4(1,2,4,8),
                                         (v & ushort4(0x7c00)) != ushort4(0x7c00));
            mask_bits |= uint(valid.x | valid.y | valid.z | valid.w) << j;
        }
        for (; j < end; ++j)
            if ((bits[col+j]&0x7c00u) != 0x7c00u) mask_bits |= 1u << j;
        selected[(col-r0)/32] = mask_bits;
        count += popcount(mask_bits);
    }
    const ushort group = tiitg/32;
    const int group_sum = simd_sum(count);
    const int prefix = simd_prefix_exclusive_sum(count);
    if (tiitg%32 == 0) totals[group] = group_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int write = prefix;
    int total = 0;
    FOR_UNROLL (short g = 0; g < 8; ++g) {
        if (g < group) write += totals[g];
        total += totals[g];
    }
    for (int col = r0; col < r1 && write < args.n_kv_max; col += 32) {
        uint live = selected[(col-r0)/32];
        while (live && write < args.n_kv_max) {
            const uint key = col + ctz(live);
            pidx[write++] = as_type<int>(key | (uint(bits[key]) << 16));
            live &= live-1;
        }
    }
    for (int j = min(total,args.n_kv_max)+tiitg; j < args.n_kv_max_padded; j += 256)
        pidx[j] = -1;
    return;
}
