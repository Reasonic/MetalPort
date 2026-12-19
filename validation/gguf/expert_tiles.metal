// One descriptor covers up to 64 assignments to the same expert. The four
// 16-row products share one dequantization and retain independent FP32 sums.
if (args.tile_width == 64 && is_same<T1, float>::value &&
    (is_same<block_q, block_iq4_xs>::value || is_same<block_q, block_q4_K>::value)) {
    const device uint * routes = (const device uint *)htpe;
    const device int * ids = (const device int *)hids;
    if (tgpig.x >= routes[0]) return;
    const device uint * descriptor = routes + 1 + 3*tgpig.x;
    const uint expert = descriptor[0];
    const uint offset = descriptor[1];
    const uint count = descriptor[2];
    const int first = tgpig.y*64;
    const int col = min(first + int(tiitg/2), args.ne0 - 1);
    const device block_q * src = (const device block_q *)(src0 + expert*args.nb02 + col*args.nb01);

    // Clamp inactive lanes to the last valid row, then scatter only live rows.
    const device T1 * act[2];
    FOR_UNROLL (int i = 0; i < 2; ++i) {
        const int entry = ids[offset + min(uint(i*32 + tiitg/4), count - 1)];
        const int slot = (entry % args.ne20) % args.ne11;
        act[i] = (const device T1 *)(src1 + (entry/args.ne20)*args.nb12 + slot*args.nb11) + 8*(tiitg%4);
    }

    threadgroup S0 * weights = (threadgroup S0 *)shmem;
    threadgroup S1 * tokens = (threadgroup S1 *)(shmem + 64*32*sizeof(S0));
    using WeightTile = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>;
    using InputTile = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>;
    using OutputTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
    auto w = WeightTile(weights, dextents<int32_t, 2>(32, 64));
    const auto shape = dextents<int32_t, 2>(32, 16);
    auto a0 = InputTile(tokens,          shape);
    auto a1 = InputTile(tokens + 16*32,  shape);
    auto a2 = InputTile(tokens + 32*32,  shape);
    auto a3 = InputTile(tokens + 48*32,  shape);
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto sum0 = mm.get_destination_cooperative_tensor<InputTile, WeightTile, float>();
    auto sum1 = mm.get_destination_cooperative_tensor<InputTile, WeightTile, float>();
    auto sum2 = mm.get_destination_cooperative_tensor<InputTile, WeightTile, float>();
    auto sum3 = mm.get_destination_cooperative_tensor<InputTile, WeightTile, float>();

    for (int k = 0; k < args.ne00; k += 32) {
        // Fetch both rows before the barrier so loads can overlap unpacking.
        const auto lo = (S1_2x4)(*(const device T1_2x4 *)(act[0] + k));
        const auto hi = (S1_2x4)(*(const device T1_2x4 *)(act[1] + k));
        S0_4x4 pack;
        dequantize_func(src + k/256, (k%256)/16 + tiitg%2, pack);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup S0_4x4 *)(weights + 16*tiitg) = pack;
        *(threadgroup S1_2x4 *)(tokens + 8*tiitg) = lo;
        if (count > 32) *(threadgroup S1_2x4 *)(tokens + 32*32 + 8*tiitg) = hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(a0, w, sum0);
        if (count > 16) mm.run(a1, w, sum1);
        if (count > 32) mm.run(a2, w, sum2);
        if (count > 48) mm.run(a3, w, sum3);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * result = (threadgroup float *)shmem;
    const auto out_shape = dextents<int32_t, 2>(64, 16);
    auto out0 = OutputTile(result,         out_shape);
    auto out1 = OutputTile(result + 16*64, out_shape);
    auto out2 = OutputTile(result + 32*64, out_shape);
    auto out3 = OutputTile(result + 48*64, out_shape);
    sum0.store(out0);
    if (count > 16) sum1.store(out1);
    if (count > 32) sum2.store(out2);
    if (count > 48) sum3.store(out3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tiitg/16; r < count; r += 8) {
        const int id = ids[offset + r];
        const int x = (tiitg%16)*4;
        const uint64_t row = uint64_t(id/args.ne20)*args.ne1 + id%args.ne20;
        device float * y = (device float *)dst + row*args.ne0 + first;
        if (first + x + 4 <= args.ne0) {
            *(device packed_float4 *)(y + x) = *(threadgroup float4 *)(result + r*64 + x);
        } else {
            for (int j = x; first + j < args.ne0; ++j) y[j] = result[r*64 + j];
        }
    }
    return;
}
