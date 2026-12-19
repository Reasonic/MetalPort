// Four-tap causal convolution on a token-major projection. Each thread owns
// one channel for a short span. Only span zero can touch that channel's cache.
kernel void kernel_mp_stream_conv(
        constant uint4 & dims,
        device float * state,
        device const float * projection,
        device const float * filter,
        device float * result,
        uint2 pos [[thread_position_in_grid]]) {
    const uint channel = pos.x;
    const uint start = pos.y*8;
    if (channel >= dims.x || start >= dims.y) return;
    const device float * input = projection + channel;
    const uint stride = dims.z;
    const float4 weights = float4(*(device const packed_float4 *)(filter + 4ul*channel));
    float4 window;
    if (start == 0) {
        window.yzw = float3(*(device packed_float3 *)(state + 3ul*channel));
        // The old state is now private. All other spans take their history
        // from the projection, so no cross-thread synchronization is needed.
        FOR_UNROLL (int j = 0; j < 3; ++j) {
            state[3ul*channel+j] = input[ulong(dims.y-3+j)*stride];
        }
    } else {
        FOR_UNROLL (int j = 0; j < 3; ++j) {
            window[j+1] = input[ulong(start-3+j)*stride];
        }
    }
    FOR_UNROLL (int i = 0; i < 8; ++i) {
        if (start+i < dims.y) {
            window = float4(window.yzw, input[ulong(start+i)*stride]);
            const float v = dot(window, weights);
            result[ulong(start+i)*dims.x+channel] = v/(1.0f + exp(-v));
        }
    }
}
