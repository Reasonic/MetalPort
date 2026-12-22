// Read the existing history + prompt directly in [channel, token] order.
// History persistence is a separate graph output, unaffected by this fusion.
kernel void kernel_mp_replay_conv(
        constant uint4 & dims,
        device const float * x,
        device const float * filter,
        device float * result,
        uint2 pos [[thread_position_in_grid]]) {
    const uint channel = pos.x;
    const uint start = pos.y*8;
    if (channel >= dims.x || start >= dims.y) return;
    const float4 weights = float4(*(device const packed_float4 *)(filter + 4ul*channel));
    device const float * input = x + ulong(start)*dims.z + channel;
    float4 window = float4(0.f, input[0], input[dims.z], input[2ul*dims.z]);
    FOR_UNROLL (uint i = 0; i < 8; ++i) {
        if (start+i < dims.y) {
            window = float4(window.yzw, input[ulong(i+3)*dims.z]);
            const float v = dot(window, weights);
            result[ulong(start+i)*dims.x+channel] = v/(1.0f + exp(-v));
        }
    }
}
