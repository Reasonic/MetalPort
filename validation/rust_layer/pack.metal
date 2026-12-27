#include <metal_stdlib>
using namespace metal;

// Both projections have the same contiguous layout. One work item casts
// four channels of both. The pointwise casts never touch the attention mask.
kernel void pack_kv(device const float4 *k [[buffer(0)]],
                    device const float4 *v [[buffer(1)]],
                    device half4 *keys [[buffer(2)]],
                    device half4 *values [[buffer(3)]],
                    constant uint &vectors [[buffer(4)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < vectors) {
        keys[i]=half4(k[i]);
        values[i]=half4(v[i]);
    }
}
