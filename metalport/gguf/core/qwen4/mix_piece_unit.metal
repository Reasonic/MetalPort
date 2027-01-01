// Qwen4's mix for pieces of a prompt, from 17 rows on, on the matrix unit of an M5: its two products. The norm and the 4 amounts are in mix_piece.metal. Inputs and weights are FP16, sums FP32.
//
// A SIMD group multiplies 16 rows with 32 inputs x 32 outputs at once. It opens the weights once for SETS times 16 rows.
#include "qwen4/unit.metalh"
constant int WIDTH = 2048, STREAMS = 4, LOW = 256, ALL = STREAMS*WIDTH;
constant int SETS = 2;
#define BEGIN_SETS(l, r, c, have) \
    Unit unit; \
    auto l = unit.get_left_input_cooperative_tensor<half, half, float>(); \
    auto r = unit.get_right_input_cooperative_tensor<half, half, float>(); \
    decltype(unit.get_destination_cooperative_tensor<decltype(l), decltype(r), float>()) c[SETS]; \
    const Hands have(l, r); \
    EVERY (ushort s = 0; s < SETS; ++s) EVERY (ushort i = 0; i < 16; ++i) c[s][i] = 0;
#define LEFT(l, have, x, line) EVERY (ushort i = 0; i < 4; ++i) { const half4 n = *(device const half4 *) ((x) + have.row[i]*(line) + have.from[i]); EVERY (ushort e = 0; e < 4; ++e) l[4*i + e] = n[e]; }

// 8,192 inputs to 256 values with SiLU. Groups: 8 times 32 outputs x rows/(16*SETS), 4 SIMD groups that take the inputs in turns
kernel void mix_piece_down_unit(device const uchar * down [[buffer(1)]], device const half * normed [[buffer(2)]], device half * low [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float keep[GROUPS][SETS*16*32];
    constexpr int LINE = ALL/32*34;
    const int first = at.y*16*SETS;
    device const uchar * w = down + at.x*32*LINE;
    device const half * x = normed + first*ALL;
    BEGIN_SETS(l, r, c, have)
    for (short b = sg; b < ALL/32; b += GROUPS) {
        EVERY (ushort i = 0; i < 4; ++i) {
            device const uchar * block = w + have.out[i]*LINE + b*34;
            const half d = *(device const half *) block;
            EVERY (ushort j = 0; j < 2; ++j) {
                const half4 n = half4(as_type<char4>(ushort2(*(device const packed_ushort2 *) (block + 2 + have.column[j]))))*d;
                EVERY (ushort e = 0; e < 4; ++e) r[16*j + 4*i + e] = n[e];
            }
        }
        EVERY (ushort s = 0; s < SETS; ++s) { LEFT(l, have, x + s*16*ALL + b*32, ALL) unit.run(l, r, c[s]); }
    }
    EVERY (ushort s = 0; s < SETS; ++s) EVERY (ushort i = 0; i < 16; ++i) { const auto to = c[s].get_multidimensional_index(i); keep[sg][(s*16 + int(to[1]))*32 + int(to[0])] = c[s][i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = id; n < SETS*16*32; n += GROUPS*32) {
        float v = 0;
        EVERY (short i = 0; i < GROUPS; ++i) v += keep[i][n];
        v /= STREAMS;
        low[(first + n/32)*LOW + at.x*32 + n%32] = half(v/(1 + exp(-v)));
    }
}

// 256 values to a gate for each value of each stream, and the mean of the gated streams. Groups: 64 times 32 columns x rows/(16*SETS), a SIMD group for each stream
struct Up { uint half_too; };
kernel void mix_piece_up_unit(device const uchar * up [[buffer(1)]], device const half * low [[buffer(2)]], device const half * normed [[buffer(3)]], device float * input [[buffer(4)]], device half * input16 [[buffer(5)]],
        constant Up & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float gate[STREAMS][SETS*16*32];
    const int first = at.y*16*SETS;
    device const uchar * w = up + (sg*WIDTH + at.x*32)*210;
    device const half * x = low + first*LOW;
    BEGIN_SETS(l, r, c, have)
    EVERY (short side = 0; side < 2; ++side) {          // 128 inputs each. Their bits lie in three places, so one fetch is good for two or four times 32 inputs
        uint a[2][4][2], h[4][2];
        EVERY (ushort i = 0; i < 4; ++i) EVERY (ushort j = 0; j < 2; ++j) {
            device const uchar * y = w + have.out[i]*210 + have.column[j];
            EVERY (short m = 0; m < 2; ++m) a[m][i][j] = as_type<uint>(ushort2(*(device const packed_ushort2 *) (y + 64*side + 32*m)));
            h[i][j] = as_type<uint>(ushort2(*(device const packed_ushort2 *) (y + 128 + 32*side)));
        }
        EVERY (short m = 0; m < 4; ++m) {
            EVERY (ushort i = 0; i < 4; ++i) {
                device const uchar * y = w + have.out[i]*210;
                const float d = *(device const half *) (y + 208);
                EVERY (ushort j = 0; j < 2; ++j) {
                    const uint bits = a[m%2][i][j] >> (m < 2 ? 0 : 4) & 0x0f0f0f0fu, high = h[i][j];
                    const uint code = bits | ((m == 0 ? high << 4 : m == 1 ? high << 2 : m == 2 ? high : high >> 2) & 0x30303030u);
                    const half f = half(d*((device const char *) (y + 192))[8*side + 2*m + have.column[j]/16]);
                    const half4 n = (half4(as_type<uchar4>(code)) - 32)*f;
                    EVERY (ushort e = 0; e < 4; ++e) r[16*j + 4*i + e] = n[e];
                }
            }
            EVERY (ushort s = 0; s < SETS; ++s) { LEFT(l, have, x + s*16*LOW + side*128 + m*32, LOW) unit.run(l, r, c[s]); }
        }
    }
    EVERY (ushort s = 0; s < SETS; ++s) EVERY (ushort i = 0; i < 16; ++i) { const auto to = c[s].get_multidimensional_index(i); gate[sg][(s*16 + int(to[1]))*32 + int(to[0])] = c[s][i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = id; n < SETS*16*32; n += STREAMS*32) {
        const int row = first + n/32, column = at.x*32 + n%32;
        float v = 0;
        EVERY (short h = 0; h < STREAMS; ++h) v += float(normed[(row*STREAMS + h)*WIDTH + column])/(1 + exp(-gate[h][n]));
        input[row*WIDTH + column] = v/STREAMS;
        if (p.half_too) input16[row*WIDTH + column] = half(v/STREAMS);
    }
}
