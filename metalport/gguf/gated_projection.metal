// Stream a projected gate through threadgroup memory. Never materialize
// the [features, streams, tokens] gate tensor in device memory.
kernel void kernel_mp_gated_projection(
        constant int4 & dims,
        device const block_q6_K * weights,
        device float * tokens,
        device const float4 * hidden,
        device float4 * dst,
        constant float & scale,
        threadgroup char * scratch [[threadgroup(0)]],
        uint2 tile [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_threadgroup]]) {
    constexpr int batch = 64;
    const int kdim = dims.x;
    const int width = dims.y;
    const int count = dims.z;
    const int start = tile.x*batch;
    const int column = tile.y*64;
    threadgroup half * unpacked = (threadgroup half *)scratch;
    threadgroup float4 * gates = (threadgroup float4 *)scratch;
    auto w = tensor(unpacked, dextents<int, 2>(32, 64));
    auto b = tensor(tokens, dextents<int, 2>(kdim, count));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(batch, 64, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    float4 mixed[batch/8] = {};
    for (int h = 0; h < dims.w; ++h) {
        const device block_q6_K * row = weights + (h*width + column + lane/2)*(kdim/256);
        auto acc = mm.get_destination_cooperative_tensor<decltype(b), decltype(w), float>();
        for (int k = 0; k < kdim; k += 32) {
            half4x4 pack;
            dequantize_q6_K(row + k/256, k/16%16 + lane%2, pack);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup half4x4 *)(unpacked + 16*lane) = pack;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto x = tensor(tokens + ulong(start)*kdim + k, dextents<int, 2>(32, count-start),
                            array<int, 2>({1, kdim}));
            mm.run(x, w, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto output = tensor((threadgroup float *)scratch, dextents<int, 2>(64, batch));
        acc.store(output);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (int i = 0; i < batch/8; ++i) {
            const int t = start + i*8 + lane/16;
            if (t < count) {
                const ulong offset = (ulong(t)*dims.w + h)*(width/4) + column/4 + lane%16;
                const float4 prob = 1.0f/(1.0f + exp(-gates[i*128 + lane]));
                mixed[i] = fma(hidden[offset], prob, mixed[i]);
            }
        }
    }
    FOR_UNROLL (int i = 0; i < batch/8; ++i) {
        const int t = start + i*8 + lane/16;
        if (t < count) dst[ulong(t)*(width/4) + column/4 + lane%16] = scale*mixed[i];
    }
}
