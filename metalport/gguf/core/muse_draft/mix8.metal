// The factors of the draft's convolutions with weights of 8 bits instead of 16. The order bf16.i8.tiles16 is described in mix8.mm.
#define M8_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
constant int M8_WIDTH = 6656, M8_OUTPUTS = 1664, M8_TILE = 4096 + 32;
constant short m8_sets = rows > 8 ? 2 : 1;              // eight rows are the columns of one 8 x 8 matrix

// out[row][output] = weights times x. Groups: outputs/16, 13 SIMD groups with two tiles each
kernel void dt_mix8(device const uchar * weights [[buffer(1)]], device const float4 * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint m [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[13][16][16];
    const short fm = ((lane/4) & 4) + (lane/2)%4, fn = ((lane/4) & 2)*2 + (lane%2)*2;           // what a thread has of an 8 x 8 matrix: row fm, columns fn and fn + 1
    device const float4 * text[2][2];
    float acc[2][2][2] = {};
    M8_UNROLL (short g = 0; g < 2; ++g) if (g < m8_sets) M8_UNROLL (short e = 0; e < 2; ++e) text[g][e] = x + min(8*g + fn + e, rows - 1)*(M8_WIDTH/4) + fm;
    for (short b = 2*sg; b < 2*sg + 2; ++b) {
        device const uchar * tile = weights + (ulong(m)*(M8_WIDTH/256) + b)*M8_TILE;
        simdgroup_float8x8 sum[2][2];
        M8_UNROLL (short g = 0; g < 2; ++g) if (g < m8_sets) M8_UNROLL (short t = 0; t < 2; ++t) sum[g][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (short p = 0; p < 8; ++p) {
            simdgroup_half8x8 y[2][4];
            M8_UNROLL (short g = 0; g < 2; ++g) if (g < m8_sets) M8_UNROLL (short e = 0; e < 2; ++e) { const half4 v = half4(text[g][e][b*64 + 8*p]); M8_UNROLL (short k = 0; k < 4; ++k) y[g][k].thread_elements()[e] = v[k]; }
            const uint4 all = ((device const uint4 *) tile)[p*32 + lane];
            M8_UNROLL (short t = 0; t < 2; ++t) {
                const half4 one = half4(as_type<char4>(all[2*t])), two = half4(as_type<char4>(all[2*t + 1]));
                M8_UNROLL (short k = 0; k < 4; ++k) {
                    simdgroup_half8x8 a; a.thread_elements()[0] = one[k]; a.thread_elements()[1] = two[k];
                    M8_UNROLL (short g = 0; g < 2; ++g) if (g < m8_sets) simdgroup_multiply_accumulate(sum[g][t], a, y[g][k], sum[g][t]);
                }
            }
        }
        device const half * scale = (device const half *) (tile + 4096) + fm;
        M8_UNROLL (short g = 0; g < 2; ++g) if (g < m8_sets) M8_UNROLL (short t = 0; t < 2; ++t) M8_UNROLL (short e = 0; e < 2; ++e) acc[g][t][e] += float(scale[8*t])*sum[g][t].thread_elements()[e];
    }
    M8_UNROLL (short g = 0; g < 2; ++g) if (g < m8_sets) M8_UNROLL (short t = 0; t < 2; ++t) M8_UNROLL (short e = 0; e < 2; ++e) part[sg][8*g + fn + e][t*8 + fm] = acc[g][t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id >= 16*rows) return;
    float v = 0;
    M8_UNROLL (short s = 0; s < 13; ++s) v += part[s][id/16][id%16];
    out[id/16*M8_OUTPUTS + m*16 + id%16] = v;
}
