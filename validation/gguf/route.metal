// MetalPort's alternative body for the b13044 mul_mm_id routing prepass.
// A dispatch has one thread per expert. Each flat index names a unique
// (token, slot), even if a token selects the same expert more than once.
    const uint lane = tpitg;
    const uint experts = uint(FC_mul_mm_id_map0_ne02);
    const uint rows = uint(args.ne21) * uint(ne20);
    threadgroup atomic_uint * cursor = (threadgroup atomic_uint *) shmem;
    threadgroup uint * tiles = (threadgroup uint *) (cursor + experts);
    device uint * descriptors = (device uint *) htpe;
    device int * entries = (device int *) hids;
    constexpr uint width = MP_TILE;

    atomic_store_explicit(cursor + lane, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = lane; row < rows; row += experts) {
        const uint token = row / ne20;
        device const int * ids = (device const int *)(src2 + token * args.nb21);
        const uint expert = uint(ids[row % ne20]);
        if (expert < experts) {
            atomic_fetch_add_explicit(cursor + expert, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(cursor + lane, memory_order_relaxed);
    const uint ntiles = (count + width - 1) / width;
#if MP_PARALLEL
    // Inclusive scan of both counts, then convert to exclusive offsets.
    uint end = count;
    uint tile_end = ntiles;
    tiles[lane] = ntiles;
    for (uint step = 1; step < experts; step *= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane >= step) {
            end += atomic_load_explicit(cursor + lane - step, memory_order_relaxed);
            tile_end += tiles[lane - step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        atomic_store_explicit(cursor + lane, end, memory_order_relaxed);
        tiles[lane] = tile_end;
    }
    const uint start = end - count;
    const uint tile_start = tile_end - ntiles;
    if (lane + 1 == experts) descriptors[0] = tile_end;
#else
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint offset = 0;
        uint tile = 0;
        for (uint e = 0; e < experts; ++e) {
            const uint n = atomic_load_explicit(cursor + e, memory_order_relaxed);
            tiles[e] = tile;
            atomic_store_explicit(cursor + e, offset, memory_order_relaxed);
            offset += n;
            tile += (n + width - 1) / width;
        }
        descriptors[0] = tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint start = atomic_load_explicit(cursor + lane, memory_order_relaxed);
    const uint tile_start = tiles[lane];
#endif
    atomic_store_explicit(cursor + lane, start, memory_order_relaxed);
    for (uint i = 0; i < ntiles; ++i) {
        const uint base = 1 + 3 * (tile_start + i);
        descriptors[base] = lane;
        descriptors[base + 1] = start + i * width;
        descriptors[base + 2] = min(width, count - i * width);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = lane; row < rows; row += experts) {
        const uint token = row / ne20;
        device const int * ids = (device const int *)(src2 + token * args.nb21);
        const uint expert = uint(ids[row % ne20]);
        if (expert < experts) {
            const uint slot = atomic_fetch_add_explicit(cursor + expert, 1u, memory_order_relaxed);
            entries[slot] = int(row);
        }
    }
