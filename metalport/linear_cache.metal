#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// One SIMD group per output row. Mirror the FP32 vector dot reduction
// on the validated MPS path. Only the weight loads use narrower storage.
kernel void packed_linear(device const bfloat4 *weight,
                          device const float4 *input,
                          device float *output, device const float *bias,
                          constant uint &width, constant uint &rows,
                          uint tid [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = tid / 32;
    float sums[BATCH] = {};
    #pragma clang loop unroll_count(4)
    for (uint i = lane; i < width; i += 32) {
        float4 w = float4(weight[row * width + i]);
        #pragma unroll
        for (uint b = 0; b < BATCH; ++b)
            sums[b] += dot(w, input[b * width + i]);
    }
    #pragma unroll
    for (uint b = 0; b < BATCH; ++b) {
        float value = simd_sum(sums[b]);
        if (!lane) output[b * rows + row] = WITH_BIAS ? value + bias[row] : value;
    }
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

// Four lossless 12-bit codes occupy six bytes in two contiguous planes.
// A 0xffff word (including a real collision) selects the source float4.
kernel void pack_compact(device const uint4 *src, device uchar4 *codes,
                         device atomic_uint *status, constant uint &slot,
                         constant uint &vectors, uint i [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint4 bits = src[i];
    uint4 mag = bits & 0x7fffffffu;
    bool invalid = any((bits & 0xffffu) != 0u) || any(mag >= 0x7f800000u)
                 || any((mag > 0u) & (mag < 0x00800000u));
    uint4 e = ((bits >> 23) & 255u) - 111u;
    uint word = e.x | (e.y << 4) | (e.z << 8) | (e.w << 12);
    bool escape = any(e > 15u) || word == 65535u;
    codes[i] = uchar4(((bits >> 16) & 127u) | ((bits >> 24) & 128u));
    auto high = reinterpret_cast<device ushort *>(codes + vectors);
    high[i] = ushort(escape ? 65535u : word);
    // Bits 0 and 1 report storage and output failures. Higher bits count
    // source reads. The host bounds the matrix to fewer than 2^30 weights.
    uint count = simd_sum(uint(escape));
    if (simd_any(invalid) && lane == 0)
        atomic_fetch_or_explicit(status + slot, 1u, memory_order_relaxed);
    if (count && lane == 0)
        atomic_fetch_add_explicit(status + slot, count << 2, memory_order_relaxed);
}

kernel void compact_linear(device const uchar4 *codes, device const float4 *src,
                           device const float4 *x, device float *y, device const float *bias,
                           constant uint &width, constant uint &rows, constant uint &vectors,
                           uint tid [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    auto high = reinterpret_cast<device const ushort *>(codes + vectors);
    uint row = tid / 32;
    float sums[BATCH] = {};
    #pragma clang loop unroll_count(4)
    for (uint i = lane; i < width; i += 32) {
        uint j = row * width + i;
        uint word = high[j];
        uint4 e = ((uint4(word) >> uint4(0,4,8,12)) & 15u) + 111u;
        uint4 bits = uint4(codes[j]);
        float4 w = as_type<float4>(((bits & 128u) << 24) | (e << 23) | ((bits & 127u) << 16));
        if (word == 65535u) w = src[j];
        #pragma unroll
        for (uint b = 0; b < BATCH; ++b)
            sums[b] += dot(w, x[b * width + i]);
    }
    #pragma unroll
    for (uint b = 0; b < BATCH; ++b) {
        float value = simd_sum(sums[b]);
        if (!lane) y[b * rows + row] = WITH_BIAS ? value + bias[row] : value;
    }
}
