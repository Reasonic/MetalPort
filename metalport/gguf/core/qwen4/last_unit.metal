// Qwen4's output table on the matrix unit of an M5, Q6_K in the file's order. Fast mode: inputs and weights are FP16, the sums FP32. The unit always takes 16 rows.
#include "qwen4/unit.metalh"
#include "qwen4/q6.metalh"
constant int WIDTH = 2048, TOKENS = 248320, LINE = WIDTH/256*Q6::BYTES;
inline uint four(device const uchar * at) { return as_type<uint>(ushort2(*(device const packed_ushort2 *) at)); }

// Groups: TOKENS/32
kernel void last_unit(device const uchar * w [[buffer(1)]], device const half * x [[buffer(2)]], device float * scores [[buffer(3)]],
        uint at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    BEGIN_UNIT(l, r, c, have)
    w += ulong(at)*32*LINE;
    for (short b = sg; b < WIDTH/256; b += GROUPS) {
        uint low[4][4][2], high[2][4][2]; half f[8][4][2];
        EVERY (ushort i = 0; i < 4; ++i) {
            device const uchar * z = w + have.out[i]*LINE + b*Q6::BYTES;
            const float d = *(device const half *) (z + Q6::ALL);
            EVERY (ushort j = 0; j < 2; ++j) {
                EVERY (short p = 0; p < 4; ++p) low[p][i][j] = four(z + 32*p + have.column[j]);
                EVERY (short p = 0; p < 2; ++p) high[p][i][j] = four(z + 128 + 32*p + have.column[j]);
                EVERY (short k = 0; k < 8; ++k) f[k][i][j] = half(d*float(((device const char *) z)[Q6::SCALES + 2*k + have.column[j]/16]));
            }
        }
        EVERY (short k = 0; k < 8; ++k) {
            LEFT_INPUTS(l, have, x + b*256 + k*32, WIDTH)
            EVERY (ushort i = 0; i < 4; ++i) EVERY (ushort j = 0; j < 2; ++j) {
                const half4 n = f[k][i][j]*(half4(as_type<uchar4>(Q6::codes(low[k/4*2 + k%2][i][j], high[k/4][i][j], k))) - 32);
                EVERY (ushort e = 0; e < 4; ++e) r[16*j + 4*i + e] = n[e];
            }
            unit.run(l, r, c);
        }
    }
    SUM_UP(c, scores + at*32, TOKENS)
}
