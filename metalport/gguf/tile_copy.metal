
// Transpose through threadgroup memory. Copy bits, including signed zeros.
// Rows of the source may have a padded pitch. Leading axes can be views.
kernel void kernel_mp_tile_copy(
        constant ggml_metal_kargs_cpy & a,
        device const char * src,
        device char * dst,
        uint3 g [[threadgroup_position_in_grid]],
        ushort3 t [[thread_position_in_threadgroup]]) {
    constexpr uint side = MP_TILE;
    threadgroup uint tile[side][side+1];
    const uint i2 = g.z % uint(a.ne02);
    const uint i3 = g.z / uint(a.ne02);
    device const uint * in = (device const uint *)(src + i2*a.nb02 + i3*a.nb03);
    device uint * out = (device uint *)(dst + i2*a.nb2 + i3*a.nb3);
    const uint x = g.x*side;
    const uint y = g.y*side;
    for (uint j = t.y; j < side; j += 8) {
        if (x+t.x < uint(a.ne01) && y+j < uint(a.ne00)) {
            tile[j][t.x] = in[(y+j)*(a.nb00/4) + x+t.x];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = t.y; j < side; j += 8) {
        if (y+t.x < uint(a.ne00) && x+j < uint(a.ne01)) {
            out[(x+j)*(a.nb1/4) + y+t.x] = tile[t.x][j];
        }
    }
}
