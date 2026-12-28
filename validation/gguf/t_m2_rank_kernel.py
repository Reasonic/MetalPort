"""Metal source of the ranked output head: a cheap score for every token, the exact score only where it can matter.

The copy keeps two bits of each Q6_K weight, the scales and one number per row: how large the error of the cheap score is
for an input of length one, as a standard deviation. Dropping bits makes a row shorter along its own direction, and the best
tokens are those whose row points along the input. Their cheap scores would be low by 2 to 4 standard deviations on average.
So the copy scales each row back until its product with the exact row is the squared length of that row. The mean error of
winners is then about 0. KEEP deviations are added to every cheap score, an estimate of the best score a row could have. The
exact score of the best cheap row is then a floor. Rows below it cannot win unless their own error is beyond KEEP standard
deviations. All others get the exact product, with the operations of the one-row Q6_K kernel.
"""
GAIN, SHIFT = 15.43, -24.18   # least squares of (weight code - 32) on its two high bits, over both Qwen3.5 heads

KERNEL = r"""
// Blocks of 32 rows. For each 512 columns and each row 41 uints: 32 with 16 bit pairs each (weight 4k + c at bit 8c + 2k), 32 scales,
// two factors. So a SIMD group reads a block from front to back. Then the 32 errors.
constant float MP_GAIN = @GAIN@f, MP_SHIFT = @SHIFT@f;
inline int mp_rank_words(int K) { return 32*(K/512*41 + 1); }
kernel void kernel_mp_rank_copy(constant int4 & a [[buffer(0)]], device const block_q6_K * w [[buffer(1)]], device uint * out [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int K = a.x, G = K/16;
    device uint * block = out + ulong(row/32)*mp_rank_words(K);
    float ww = 0, wc = 0, cc = 0;
    for (int g = lane; g < G; g += 32) {
        device const block_q6_K & x = w[ulong(row)*(K/256) + g/16];
        const short h = g%16/8, j = g%8/2, e = g%2;
        const float s = float(x.d)*x.scales[g%16];
        uint u = 0;
        for (short v = 0; v < 16; ++v) {
            const uint hi = (x.qh[32*h + 16*e + v] >> (2*j)) & 3, lo = (x.ql[64*h + 32*(j & 1) + 16*e + v] >> (4*(j >> 1))) & 15;
            u |= hi << (8*(v%4) + 2*(v/4));
            const float exact = s*(float(16*hi + lo) - 32.f), cheap = s*(MP_GAIN*hi + MP_SHIFT);
            ww += exact*exact; wc += exact*cheap; cc += cheap*cheap;
        }
        device uint * part = block + (g/32*32 + row%32)*41;
        part[lane] = u; ((device char *)(part + 32))[lane] = x.scales[g%16];
    }
    ww = simd_sum(ww); wc = simd_sum(wc); cc = simd_sum(cc);
    const float gain = wc > 0.25f*ww && ww > 0 ? ww/wc : 1.f, error = sqrt(max(ww - 2.f*gain*wc + gain*gain*cc, 0.f)/K);
    for (int b = lane; b < K/256; b += 32) ((device half *)(block + (b/2*32 + row%32)*41 + 40))[b%2] = half(gain*float(w[ulong(row)*(K/256) + b].d));
    if (lane == 0) ((device float *)block)[K/512*32*41 + row%32] = error;
}
struct mp_rank_args { int K, M; float keep; int unused; };
// 32 rows per SIMD group. Each lane holds its part of the input and walks down the rows with it.
kernel void kernel_mp_rank_first(constant mp_rank_args & a [[buffer(0)]], device const uint * w [[buffer(1)]], device const float4 * x [[buffer(2)]],
        device float * dst [[buffer(3)]], device float2 * best [[buffer(4)]],
        uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    constexpr short R = 32;
    const uint block = tg*groups + sg;
    if (block*R >= uint(a.M)) return;
    device const uint * p = w + ulong(block)*mp_rank_words(a.K);
    float acc[R], size = 0;
    FOR_UNROLL (short r = 0; r < R; ++r) acc[r] = 0;
    for (int g = lane; g < a.K/16; g += 32) {
        float4 y[4];
        FOR_UNROLL (short k = 0; k < 4; ++k) { y[k] = x[4*g + k]; size += dot(y[k], y[k]); }
        const float4 s = y[0] + y[1] + y[2] + y[3];
        const float shift = MP_SHIFT*(s.x + s.y + s.z + s.w);
        FOR_UNROLL (short k = 0; k < 4; ++k) y[k] *= MP_GAIN;
        FOR_UNROLL (short r = 0; r < R; ++r) {
            const uint u = p[lane];
            float t = shift;
            FOR_UNROLL (short k = 0; k < 4; ++k) t += dot(float4(as_type<uchar4>((u >> (2*k)) & 0x03030303u)), y[k]);
            acc[r] += float(((device const half *)(p + 40))[lane/16])*float(((device const char *)(p + 32))[lane])*t;
            p += 41;
        }
    }
    float mine = 0;
    FOR_UNROLL (short r = 0; r < R; ++r) { const float sum = simd_sum(acc[r]); if (lane == r) mine = sum; }
    const float wide = a.keep*sqrt(simd_sum(size)), error = ((device const float *)p)[lane];
    dst[block*R + lane] = mine + wide*error;
    const float top = simd_max(mine);
    const uint at = simd_min(mine == top ? uint(lane) : 32u);
    if (lane == 0) best[block] = float2(top, as_type<float>(block*R + at));
}
// The one-row Q6_K product of ggml with one row per SIMD group.
inline float mp_rank_exact(device const block_q6_K * x, device const float * yy, int nb, ushort tiisg) {
    float sumf = 0.f, yl[16];
    const short tid = tiisg/2, ix = tiisg%2, ip = tid/8, il = tid%8, l0 = 4*il, is = 8*ip + l0/16;
    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + 64*ip + l0, * q2 = q1 + 32, * qh = x[i].qh + 32*ip + l0;
        device const int8_t * sc = x[i].scales + is;
        device const float * y = yy + i*QK_K + 128*ip + l0;
        for (short l = 0; l < 4; ++l) { yl[4*l + 0] = y[l]; yl[4*l + 1] = y[l + 32]; yl[4*l + 2] = y[l + 64]; yl[4*l + 3] = y[l + 96]; }
        float4 sums = {0.f, 0.f, 0.f, 0.f};
        FOR_UNROLL (short l = 0; l < 4; ++l) {
            sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32);
            sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32);
            sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & 0x30) << 0)) - 32);
            sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & 0xC0) >> 2)) - 32);
        }
        sumf += x[i].d * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
    }
    return simd_sum(sumf);
}
kernel void kernel_mp_rank_floor(constant mp_rank_args & a [[buffer(0)]], device const block_q6_K * w [[buffer(1)]], device const float * x [[buffer(2)]],
        device const float2 * best [[buffer(4)]], device float * level [[buffer(5)]], ushort lane [[thread_index_in_simdgroup]]) {
    float2 mine = float2(-INFINITY, 0);
    for (int i = lane; i < a.M/32; i += 32) if (best[i].x > mine.x) mine = best[i];
    const float top = simd_max(mine.x);
    const uint row = simd_min(mine.x == top ? as_type<uint>(mine.y) : uint(a.M));
    const float value = row < uint(a.M) ? mp_rank_exact(w + ulong(row)*(a.K/256), x, a.K/256, lane) : -INFINITY;
    if (lane == 0) { level[0] = value; level[1] = 0; }
}
kernel void kernel_mp_rank_second(constant mp_rank_args & a [[buffer(0)]], device const block_q6_K * w [[buffer(1)]], device const float * x [[buffer(2)]],
        device float * dst [[buffer(3)]], device const float * level [[buffer(5)]], device atomic_uint * count [[buffer(6)]],
        uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    const uint block = tg*groups + sg;
    if (block*32 >= uint(a.M)) return;
    // Not below the floor, which also keeps a NaN.
    uint left = uint(simd_or(dst[block*32 + lane] < level[0] ? 0u : 1u << lane));
    @COUNT@
    for (; left; left &= left - 1) {
        const uint row = block*32 + ctz(left);
        const float value = mp_rank_exact(w + ulong(row)*(a.K/256), x, a.K/256, lane);
        if (lane == 0) dst[row] = value;
    }
}
""".replace("@GAIN@", str(GAIN)).replace("@SHIFT@", str(SHIFT))
COUNT = "if (left && lane == 0) atomic_fetch_add_explicit(count, popcount(left), memory_order_relaxed);"
