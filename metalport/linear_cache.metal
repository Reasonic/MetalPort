#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// One SIMD group per output row. Mirror the FP32 vector dot reduction
// on the validated MPS path. Only the weight loads use narrower storage.
kernel void packed_linear(device const bfloat4 *weight,
                          device const float4 *input,
                          device float *output,
                          constant uint &width,
                          uint tid [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = tid / 32;
    float sum = 0;
    for (uint i = lane; i < width; i += 32)
        sum += dot(float4(weight[row * width + i]), input[i]);
    float value = simd_sum(sum);
    if (!lane) output[row] = value;
}

// In one pass, keep the high 16 bits only if all discarded bits are zero.
// Reject infinities, NaNs and subnormals before using the compact copy.
kernel void pack_exact(device const uint4 *src, device ushort4 *dst,
                       device atomic_uint *invalid, constant uint &slot,
                       uint i [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint4 bits = src[i];
    uint4 mag = bits & 0x7fffffffu;
    bool bad = any((bits & 0xffffu) != 0u) || any(mag >= 0x7f800000u)
             || any((mag > 0u) & (mag < 0x00800000u));
    dst[i] = ushort4(bits >> 16);
    if (simd_any(bad) && lane == 0)
        atomic_store_explicit(invalid + slot, 1u, memory_order_relaxed);
}

// Check the actual packed kernel against the original PyTorch projection.
// The preceding pack pass has already set bit 0 for inexact weights.
kernel void verify_projection(device const uint *expected,
                              device const uint *actual,
                              device atomic_uint *invalid,
                              constant uint &slot,
                              uint i [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    bool bad = expected[i] != actual[i] || (actual[i] & 0x7fffffffu) >= 0x7f800000u;
    if (simd_any(bad) && lane == 0)
        atomic_fetch_or_explicit(invalid + slot, 2u, memory_order_relaxed);
}
