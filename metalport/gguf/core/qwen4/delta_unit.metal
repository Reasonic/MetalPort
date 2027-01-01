// The two products of Qwen4's delta net on the matrix unit of an M5, weights in the file's order. What lies between them is delta_middle in delta.metal. Fast mode: inputs and weights are
// FP16, the sums FP32. The unit always takes 16 rows, so the time hardly depends on their number.
#include "qwen4/unit.metalh"
#include "qwen4/q5.metalh"
constant int WIDTH = 2048, INNER = 4096, PRODUCTS = 8192 + INNER;

// Groups: PRODUCTS/32
kernel void delta_input_unit(device const uchar * w [[buffer(1)]], device const half * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    BEGIN_UNIT(l, r, c, have)
    w += at*32*(WIDTH/256*Q5::BYTES);
    for (short b = sg; b < WIDTH/256; b += GROUPS) {
        Q5 q[4]; uint high[4][2], low[4][4][2];
        EVERY (ushort i = 0; i < 4; ++i) {
            device const uchar * z = w + have.out[i]*(WIDTH/256*Q5::BYTES) + b*Q5::BYTES;
            q[i] = Q5(z);
            EVERY (ushort j = 0; j < 2; ++j) { high[i][j] = *(device const uint *) (z + Q5::HIGH + have.column[j]); EVERY (short p = 0; p < 4; ++p) low[p][i][j] = *(device const uint *) (z + Q5::LOW + 32*p + have.column[j]); }
        }
        EVERY (short k = 0; k < 8; ++k) {
            LEFT_INPUTS(l, have, x + b*256 + k*32, WIDTH)
            EVERY (ushort i = 0; i < 4; ++i) {
                const half2 p = half2(q[i].pair(k));
                EVERY (ushort j = 0; j < 2; ++j) { const half4 n = fma(half4(as_type<uchar4>(Q5::codes(low[k/2][i][j], high[i][j], k))), p.x, -p.y); EVERY (ushort e = 0; e < 4; ++e) r[16*j + 4*i + e] = n[e]; }
            }
            unit.run(l, r, c);
        }
    }
    SUM_UP(c, out + at*32, PRODUCTS)
}
// Groups: WIDTH/32
kernel void delta_output_unit(device const uchar * w [[buffer(1)]], device const half * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    BEGIN_UNIT(l, r, c, have)
    w += at*32*(INNER/32*34);
    for (short b = sg; b < INNER/32; b += GROUPS) {
        LEFT_INPUTS(l, have, x + b*32, INNER)
        EVERY (ushort i = 0; i < 4; ++i) {
            device const uchar * z = w + have.out[i]*(INNER/32*34) + b*34;
            const half d = *(device const half *) z;
            EVERY (ushort j = 0; j < 2; ++j) { const half4 n = d*half4(as_type<char4>(ushort2(*(device const packed_ushort2 *) (z + 2 + have.column[j])))); EVERY (ushort e = 0; e < 4; ++e) r[16*j + 4*i + e] = n[e]; }
        }
        unit.run(l, r, c);
    }
    SUM_UP(c, out + at*32, WIDTH)
}
