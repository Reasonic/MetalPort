// The BF16 matrices of Muse's draft on chips with a matrix unit (M5), 1 to 16 rows. The steps are in tiles.mm.
// Weights in the order bf16.rows32: 32 outputs x 64 inputs, 4,096 bytes, output by output. These blocks go along the inputs first. A weight becomes FP16 on the way into
// the unit, which keeps all 8 bits of it from 2^-14 up, and so does a normed value, which is far below 65,504. The sums are FP32.
#include "q4_unit.metalh"
constant int DU_INPUTS = 6656, DU_OUTPUTS = 1664, DU_BLOCK = 4096;
constant ushort DU_GROUPS = 8;

// out[row][output] = weights times x. Groups: outputs/32 of 256
kernel void du_mix(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[DU_GROUPS*MOST];
    Unit unit;
    auto l = unit.get_left_input_cooperative_tensor<half, half, float>();
    auto r = unit.get_right_input_cooperative_tensor<half, half, float>();
    auto c = unit.get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    device const uchar * from[8];           // four inputs of one output
    EVERY (ushort i = 0; i < 8; ++i) { const auto at = r.get_multidimensional_index(ushort(4*i)); from[i] = w + ulong(tg)*(DU_INPUTS/64*DU_BLOCK) + int(at[1])*128 + int(at[0])*2; }
    device const float * in[4]; bool live[4];
    EVERY (ushort k = 0; k < 4; ++k) { const auto at = l.get_multidimensional_index(ushort(4*k)); live[k] = int(at[1]) < rows; in[k] = x + (live[k] ? int(at[1]) : 0)*DU_INPUTS + int(at[0]); }
    EVERY (ushort i = 0; i < 16; ++i) c[i] = 0;
    for (int g = group; g < DU_INPUTS/64; g += DU_GROUPS) EVERY (short side = 0; side < 2; ++side) {
        EVERY (ushort k = 0; k < 4; ++k) { const half4 n = live[k] ? half4(*(device const float4 *) (in[k] + 64*g + 32*side)) : half4(0); EVERY (ushort e = 0; e < 4; ++e) l[4*k + e] = n[e]; }
        EVERY (ushort i = 0; i < 8; ++i) { const half4 n = half4(as_type<float4>(uint4(*(device const ushort4 *) (from[i] + g*DU_BLOCK + 64*side)) << 16)); EVERY (ushort e = 0; e < 4; ++e) r[4*i + e] = n[e]; }
        unit.run(l, r, c);
    }
    EVERY (ushort i = 0; i < 16; ++i) { const auto at = c.get_multidimensional_index(i); part[group*MOST + int(at[1])*32 + int(at[0])] = c[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*DU_GROUPS) { float v = 0; EVERY (ushort s = 0; s < DU_GROUPS; ++s) v += part[s*MOST + i]; out[i/32*DU_OUTPUTS + tg*32 + i%32] = v; }
}
