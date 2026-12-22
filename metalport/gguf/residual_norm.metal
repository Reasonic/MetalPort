
// Compute one FP32 row. Keep the residual as a separate output because
// downstream layers can read it independently of the normalized branch.
kernel void kernel_mp_residual_norm(
        constant float & eps,
        device const float4 * x,
        device const float4 * residual,
        device const float * coefficients,
        device const float4 * weight,
        device float4 * updated,
        device float4 * normalized,
        constant uint & weight_rows,
        constant uint & streams,
        uint row [[threadgroup_position_in_grid]],
        uint col [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort group [[simdgroup_index_in_threadgroup]],
        uint width [[threads_per_threadgroup]]) {
    const ulong pos = ulong(row)*width + col;
    const float4 value = streams == 1 ? x[pos] + residual[pos] :
        x[ulong(row/streams)*width + col]*coefficients[row] + residual[pos];
    updated[pos] = value;

    // The eligible RMS kernels also reduce one float4 per thread, first
    // within each SIMD group and then over a zero-padded array of partials.
    threadgroup float partial[32];
    const float sum = simd_sum(dot(value, value));
    if (lane == 0) partial[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < width/32 ? partial[lane] : 0.0f);
    const float scale = 1.0f/sqrt(total/(4*width) + eps);
    normalized[pos] = (value*scale)*weight[(row%weight_rows)*width + col];
}
