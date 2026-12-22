// A block of 128 tokens walks the projection in K steps of 32 or 64.
// Store all rows of a step together so each consumer reads a contiguous tile.
kernel void kernel_mp_reorder(constant uint2 & layout, device const float4 * x,
                             device MP_VEC * packed, uint i [[thread_position_in_grid]]) {
    const uint pitch = layout.x;
    const uint step = layout.y;
    const uint row = i / pitch;
    const uint col = i % pitch;
    const uint start = (row & ~127u)*pitch + (col/step)*step*128;
    packed[start + (row % 128)*step + col % step] = MP_VEC(x[i]);
}
