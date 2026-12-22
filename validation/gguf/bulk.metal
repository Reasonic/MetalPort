// Unpack one 16-element segment per lane. The temporary belongs to this
// operation, so a changed or remapped weight cannot reuse a stale result.
kernel void kernel_mp_expand8(const device block_q8_0 * source,
                              device half4x4 * rows,
                              uint lane [[thread_position_in_grid]]) {
    half4x4 segment;
    dequantize_q8_0(source + (lane >> 1), short(lane & 1), segment);
    rows[lane] = segment;
}

kernel void kernel_mp_expand5(const device block_q5_K * source,
                              device half4x4 * rows,
                              uint lane [[thread_position_in_grid]]) {
    const device block_q5_K & q = source[lane >> 4];
    const uint chunk = lane & 15;
    const uint group = chunk >> 1;
    const uchar2 factors = get_scale_min_k4_just2(group & ~1u, group & 1, q.scales);
    const float scale = float(q.d)*factors.x;
    const float zero = float(q.dmin)*factors.y;
    const uint offset = (chunk & 1)*16;
    const device uchar * low = q.qs + (group >> 1)*32 + offset;
    const device uchar * high = q.qh + offset;
    half4x4 segment;
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        const auto a = *(const device uchar4 *)(low + 4*i);
        const auto b = *(const device uchar4 *)(high + 4*i);
        const uchar4 code = ((a >> ((group & 1)*4)) & 15) | (((b >> group) & 1) << 4);
        segment[i] = half4(float4(code)*scale - zero);
    }
    rows[lane] = segment;
}

// The host guarantees complete tiles and contiguous, single-matrix inputs.
kernel void kernel_mp_bulk(constant uint3 & dims,
                           device half * rows, device float * input,
                           device float * output, uint2 tile [[threadgroup_position_in_grid]]) {
    const int K = dims.x;
    const int M = dims.y;
    const int N = dims.z;
    const int row = tile.x*MP_COLS, token = tile.y*MP_TOKENS;
    auto w = tensor(rows + ulong(row)*K, dextents<int,2>(K, MP_COLS));
    auto x = tensor(input + ulong(token)*K, dextents<int,2>(K, MP_TOKENS));
    auto y = tensor(output + ulong(token)*M + row, dextents<int,2>(MP_COLS, MP_TOKENS),
                    array<int,2>({1, M}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(MP_TOKENS, MP_COLS, static_cast<int>(dynamic_extent),
            false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<MP_GROUPS>> dot;
    auto sums = dot.get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    dot.run(x, w, sums);
    sums.store(y);
}
