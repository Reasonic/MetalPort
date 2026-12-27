// Preserve both reductions of the four-column Q8_0 kernel. The two
// projections share the activation loads, never each other's accumulators.
kernel void kernel_mp_shared8(constant int4 & shape,
                             device const block_q8_0 * left,
                             device const block_q8_0 * right,
                             device const float * input,
                             device float * a,
                             device float * b,
                             uint2 tile [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort group [[simdgroup_index_in_threadgroup]]) {
    constexpr short rows = @ROWS@;
    const int k = shape.x, m = shape.y, blocks = k/32;
    const int start = tile.x*rows, col = tile.y*4;
    float sums[4][2*rows] = {};
    const short part = lane%4;
    for (int block=group*8+lane/4; block<blocks; block+=32) {
        FOR_UNROLL (short c=0; c<4; ++c) {
            float x[8];
            FOR_UNROLL (short i=0; i<8; ++i)
                x[i]=input[(col+c)*k+block*32+part*8+i];
            FOR_UNROLL (short r=0; r<2*rows; ++r) {
                device const block_q8_0 * w = r<rows ? left : right;
                const int index=(start+r%rows)*blocks+block;
                device const int8_t * code;
                float scale;
                if (@PLANES@) {
                    code=(device const int8_t *)w+index*32+part*8;
                    scale=((device const half *)((device const int8_t *)w+ulong(k)*m))[index];
                } else {
                    code=w[index].qs+part*8;
                    scale=w[index].d;
                }
                float sum=0.f;
                FOR_UNROLL (short i=0; i<8; ++i) sum+=code[i]*x[i];
                sums[c][r]+=sum*scale;
            }
        }
    }
    threadgroup float partial[4][2*rows][4];
    FOR_UNROLL (short c=0;c<4;++c) {
        FOR_UNROLL (short r=0;r<2*rows;++r) {
            float sum=simd_sum(sums[c][r]);
            if (!lane) partial[c][r][group]=sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Assign each column its own group for the second reduction.
    FOR_UNROLL (short r=0;r<2*rows;++r) {
        float sum=simd_sum(lane<4 ? partial[group][r][lane] : 0.f);
        if (!lane) (r<rows ? a : b)[(col+group)*m+start+r%rows]=sum;
    }
}
