// Combine two routed products and SwiGLU without storing either
// intermediate. Each route retains the same 32-wide FP32 accumulation steps.
template <typename Block>
kernel void kernel_mp_expert_pair(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * gate,
        device const char * src1,
        device const uint * routes,
        device const int * ids,
        device float * dst,
        device const char * up,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    if (tgpig.x >= routes[0]) return;
    const device uint * descriptor = routes + 1 + 3*tgpig.x;
    const uint expert = descriptor[0];
    const uint offset = descriptor[1];
    const uint count = descriptor[2];
    // One 64-column product computes two 32-column projections.
    const int first = tgpig.y*32;
    const device char * src0 = tiitg < 64 ? gate : up;
    const int col = min(first + int((tiitg%64)/2), args.ne0 - 1);
    const device Block * src = (const device Block *)(src0 + expert*args.nb02 + col*args.nb01);

    // Clamp inactive lanes to the last valid row, then scatter only live rows.
    const device float * act[2];
    FOR_UNROLL (int i = 0; i < 2; ++i) {
        const int entry = ids[offset + min(uint(i*32 + tiitg/4), count - 1)];
        const int slot = (entry % args.ne20) % args.ne11;
        act[i] = (const device float *)(src1 + (entry/args.ne20)*args.nb12 + slot*args.nb11) + 8*(tiitg%4);
    }

    threadgroup half * weights = (threadgroup half *)shmem;
    threadgroup half * tokens = (threadgroup half *)(shmem + 64*32*sizeof(half));
    using WeightTile = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using InputTile = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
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
        const auto lo = (half2x4)(*(const device float2x4 *)(act[0] + k));
        const auto hi = (half2x4)(*(const device float2x4 *)(act[1] + k));
        const device Block * p = src + k/256;
        if (is_same<Block, block_iq4_xs>::value) {
            // Each byte holds a low and high nibble for columns 16 apart.
            const device block_iq4_xs * b = (const device block_iq4_xs *)p;
            const int group = (k/32)%8;
            const int lo_scale = (b->scales_l[group/2] >> (4*(group%2))) & 15;
            const int hi_scale = (b->scales_h >> (group*2)) & 3;
            const float d = float(b->d)*((lo_scale | (hi_scale << 4)) - 32);
            const device uchar * codes = b->qs + 16*group + 8*(tiitg%2);
            half2x4 low, high;
            FOR_UNROLL (short j = 0; j < 8; ++j) {
                const float2 v = d*float2(mp_iq4_pairs[codes[j]]);
                low[j/4][j%4] = half(v.x);
                high[j/4][j%4] = half(v.y);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int pos = (tiitg/2)*32 + (tiitg%2)*8;
            *(threadgroup half2x4 *)(weights + pos) = low;
            *(threadgroup half2x4 *)(weights + pos + 16) = high;
        } else {
            half4x4 pack;
            dequantize_q4_K((const device block_q4_K *)p, (k%256)/16 + tiitg%2, pack);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup half4x4 *)(weights + 16*tiitg) = pack;
        }
        *(threadgroup half2x4 *)(tokens + 8*tiitg) = lo;
        if (count > 32) *(threadgroup half2x4 *)(tokens + 32*32 + 8*tiitg) = hi;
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
    for (uint r = tiitg/8; r < count; r += 16) {
        const int id = ids[offset + r];
        const int x = (tiitg%8)*4;
        const ulong row = ulong(id/args.ne20)*args.ne1 + id%args.ne20;
        device float * y = dst + row*args.ne0 + first;
        const threadgroup float * pair = result + r*64 + x;
        const float4 g = *(const threadgroup float4 *)pair;
        const float4 u = *(const threadgroup float4 *)(pair+32);
        const float4 value = (g / (1.0f + exp(-g))) * u;
        if (first+x+4 <= args.ne0) {
            *(device packed_float4 *)(y+x) = value;
        } else {
            for (int j = 0; first+x+j < args.ne0; ++j) y[x+j] = value[j];
        }
    }
}

typedef decltype(kernel_mp_expert_pair<block_iq4_xs>) mp_expert_pair_t;
template [[host_name("kernel_mp_expert_pair_iq4")]] kernel mp_expert_pair_t kernel_mp_expert_pair<block_iq4_xs>;
template [[host_name("kernel_mp_expert_pair_q4")]] kernel mp_expert_pair_t kernel_mp_expert_pair<block_q4_K>;
