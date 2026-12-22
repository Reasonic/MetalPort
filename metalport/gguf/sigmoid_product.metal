// Each 128-thread group computes a contiguous 512-element segment.
// The gate can be a view into a wider projection.
kernel void kernel_mp_sigmoid_product(
        constant uint4 & layout,
        device const float4 * gate,
        device const float4 * x,
        device float4 * y,
        uint2 p [[thread_position_in_grid]]) {
    const uint col = p.x;
    const uint row = p.y;
    const uint pos = row*layout.x + col;
    const float4 z = gate[row*layout.y + col];
    const float4 activation = 1 / (1 + exp(-z));
    y[pos] = x[pos]*activation;
}
