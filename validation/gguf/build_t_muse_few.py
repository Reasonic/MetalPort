"""museFew: products of a few rows (checks of drafts) on the matrix unit of M5. NOT bit-exact, fast mode only.

Stock runs up to 16 rows on the usual cores. 9 to 16 rows are one tile of 16, so they need twice the work of 8. On an M5 with
10 cores Muse takes 1.5 T products/s there, close to what those cores can do, and reading the weights is no longer the limit.
The matrix unit has several times that rate, but the stock kernel for it always works on 128 tokens. Here a tile has 8 or 16.
Weights are unpacked to half and inputs stay float, as in the stock prompt kernel. Works for every Q4_K file.

Result on an M5 with 10 cores: 16 rows took 87 to 96% of stock's time, 4 and 8 rows about 1.5 times as long, and the time was the
same for 4 and 16 rows. So unpacking to half is what costs. Dropped. INT8 below needs
0.78 ms (row scales) or 0.86 ms (packed codes) for 16 rows of 6656 x 19968 where stock needs 1.23, and is no gain up to 8 rows.
HALF has not run on a GPU.
  museFew     fastTileChain, and products of 9 to 16 rows take the new kernel
  museFew3    the same from 3 rows on
  museFewRow   museWideWalk, and products of 9 to 16 rows take INT8 with one scale for each weight row
  museFewCode  the same with the packed codes: slower, but the weights stay exact
t_muse_rows.mm times the kernels alone.
"""
import sys
from pathlib import Path

from . import build_t_decode_release as release
from . import build_t_muse as muse
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_t_muse_flat import flat

KERNEL = r"""
#ifdef GGML_METAL_HAS_TENSOR
template<int TOKENS>
kernel void kernel_mp_few(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]], device float * x [[buffer(2)]],
        device float * dst [[buffer(3)]], threadgroup half4 * codes [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int ROWS = 64, COLS = 128;
    const int ra = tg.y*ROWS, rb = tg.x*TOKENS, blocks = a.K/256;
    const ushort row = t/2, lane = t%2;
    const bool mine = ra + row < a.M;
    w += ulong(mine ? ra + row : 0)*blocks;
    x += ulong(rb)*a.K;
    dst += ulong(rb)*a.M + ra;
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, COLS, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto weights = tensor((threadgroup half *) codes, dextents<int, 2>(COLS, ROWS));
    auto shape = tensor(x, dextents<int, 2>(COLS, a.N - rb), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), float>();
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
    for (int k = 0; k < a.K; k += COLS) {
        // Each thread unpacks 64 columns: 32 bytes with 32 low and then 32 high codes, two groups with their own scale.
        device const block_q4_K & from = w[k/256];
        const short quarter = k%256/64 + lane, s = 2*quarter;
        const float2 whole = float2(from.d, from.dmin);
        half2 d, m;
        FOR_UNROLL (short j = 0; j < 2; ++j) {
            const short g = s + j;
            const uchar scale = g < 4 ? from.scales[g] & 63 : (from.scales[g + 4] & 15) | ((from.scales[g - 4] & 0xc0) >> 2);
            const uchar low   = g < 4 ? from.scales[g + 4] & 63 : (from.scales[g + 4] >> 4) | ((from.scales[g] & 0xc0) >> 2);
            d[j] = half(whole.x*scale); m[j] = half(whole.y*low);
        }
        device const uint4 * packed = (device const uint4 *)(from.qs + 32*quarter);
        half4 out[16];
        FOR_UNROLL (short v = 0; v < 8; ++v) {
            const uint four = packed[v/4][v%4];
            out[v]     = half4(as_type<uchar4>(four & 0x0f0f0f0fu))*d[0] - m[0];
            out[v + 8] = half4(as_type<uchar4>((four >> 4) & 0x0f0f0f0fu))*d[1] - m[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short v = 0; v < 16; ++v) codes[row*32 + lane*16 + v] = mine ? out[v] : half4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto inputs = tensor(x + k, dextents<int, 2>(COLS, a.N - rb), array<int, 2>({1, a.K}));
        mm.run(inputs, weights, c);
    }
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        auto at = c.get_multidimensional_index(i);
        if (rb + int(at[1]) < a.N && ra + int(at[0]) < a.M) dst[ulong(at[1])*a.M + at[0]] = c[i];
    }
}
template [[host_name("kernel_mp_few_q4_K_8")]]  kernel decltype(kernel_mp_few<8>)  kernel_mp_few<8>;
template [[host_name("kernel_mp_few_q4_K_16")]] kernel decltype(kernel_mp_few<16>) kernel_mp_few<16>;
#endif
"""


# Weights are unpacked to INT8, which is about twice as cheap. Each input is a whole number of 16 bits, cut into two INT8 digits
# that are two rows of the product: x = step*(256*high + low). Products are cheap with so few rows, so this costs little.
# BLOCKS true: codes minus 8 as in museWide, each block with its own scale, so the weights are exact.
# BLOCKS false: one INT8 scale for a weight row as in museFlat, prepared by kernel_mp_flat_rows_1, one scaling at the end.
# Both need blocks whose eight groups share a scale. a.unused is the number of tokens in a tile, 8 or 16; N is not larger.
INT8 = r"""
#ifdef GGML_METAL_HAS_TENSOR
// One threadgroup of 32 for each token. Low digits are rows 0.., high digits rows TOKENS.. of out, in the order of the packed codes.
// PLUS true: digits from 0 to 255 for the packed codes: x/step + 32768 = 256*high + low.
template<bool PLUS>
kernel void kernel_mp_digits(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device char2 * out [[buffer(2)]], device float * steps [[buffer(3)]], device float * sums [[buffer(4)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int groups = a.K/64, blocks = a.K/256;
    x += ulong(n)*a.K;
    device char2 * high = out + ulong(a.unused + n)*(a.K/2);
    out += ulong(n)*(a.K/2);
    float2 top = 0;
    for (int g = 0; g < groups; ++g) top = max(top, abs(float2(x[64*g + lane], x[64*g + 32 + lane])));
    const float step = max(simd_max(max(top.x, top.y)), 1e-30f)/32000, scale = 1/step;
    for (int b = 0; b < blocks; ++b) {
        int total = 0;
        FOR_UNROLL (short c = 0; c < 4; ++c) {
            const int g = 4*b + c;
            const int2 q = int2(rint(float2(x[64*g + lane], x[64*g + 32 + lane])*scale));
            const int2 low = PLUS ? q & 255 : ((q + 128) & 255) - 128;
            out[32*g + lane] = as_type<char2>(uchar2(low));
            high[32*g + lane] = as_type<char2>(uchar2(((q - low) >> 8) + (PLUS ? 128 : 0)));
            total += q.x + q.y;
        }
        const int all = simd_sum(total);
        if (lane == 0) sums[n*blocks + b] = all*step;
    }
    if (lane == 0) steps[n] = step;
}

template [[host_name("kernel_mp_digits")]]      kernel decltype(kernel_mp_digits<false>) kernel_mp_digits<false>;
template [[host_name("kernel_mp_digits_plus")]] kernel decltype(kernel_mp_digits<true>)  kernel_mp_digits<true>;

// PART finds out what a product waits for: 0 all of it, 1 reads and unpacks without the matrix unit, 2 unpacks the first two blocks
// of each row again and again, so nothing comes from memory, 3 only the matrix unit, with codes that stay in threadgroup memory.
template<int TOKENS, bool BLOCKS, int ROWS = 64, int GROUPS = 4, int PART = 0>
kernel void kernel_mp_few_int8(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]], device char * x [[buffer(2)]],
        device const float * steps [[buffer(3)]], device float * dst [[buffer(4)]], device const float * scales [[buffer(5)]],
        device const float * sums [[buffer(6)]], threadgroup char4 * codes [[threadgroup(0)]], threadgroup float * rows [[threadgroup(1)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    const int ra = tg.y*ROWS, blocks = a.K/256;
    const ushort row = t/2, lane = t%2;
    const bool mine = ra + row < a.M;
    w += ulong(mine ? ra + row : 0)*blocks;
    matmul2d<matmul2d_descriptor(2*TOKENS, ROWS, 256, false, true, true, BLOCKS ? matmul2d_descriptor::mode::multiply : matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<GROUPS>> mm;
    auto weights = tensor((threadgroup int8_t *) codes, dextents<int, 2>(256, ROWS));
    auto shape = tensor((device int8_t *) x, dextents<int, 2>(256, 2*TOKENS), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), int>();
    float sum[64] = {}, rest[TOKENS/2] = {};
    if (!BLOCKS) for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
    const float to_codes = BLOCKS ? 0 : 256/scales[mine ? ra + row : 0];
    int kept = 0;
    for (int b = 0; b < blocks; ++b) {
        if (PART != 3 || b == 0) {
        device const block_q4_K & from = w[PART == 2 ? b%2 : b];
        const float d = float(from.d)*(from.scales[0] & 63), m = float(from.dmin)*(from.scales[4] & 63);
        const ushort step = BLOCKS ? 0 : ushort(rint(d*to_codes)), zero = BLOCKS ? 0 : ushort(rint(128*256 + 128 - m*to_codes));
        device const uint4 * packed = (device const uint4 *)(from.qs + 64*lane);
        char4 wide[32];
        FOR_UNROLL (short v = 0; v < 16; ++v) {
            const uint four = packed[v/4][v%4];
            const uchar4 l = as_type<uchar4>(four & 0x0f0f0f0fu), h = as_type<uchar4>((four >> 4) & 0x0f0f0f0fu);
            const uchar4 lo = BLOCKS ? uchar4(l - uchar4(8)) : uchar4((ushort4(l)*step + zero) >> 8) ^ uchar4(128);
            const uchar4 hi = BLOCKS ? uchar4(h - uchar4(8)) : uchar4((ushort4(h)*step + zero) >> 8) ^ uchar4(128);
            wide[2*v]     = as_type<char4>(uchar4(lo.x, hi.x, lo.y, hi.y));
            wide[2*v + 1] = as_type<char4>(uchar4(lo.z, hi.z, lo.w, hi.w));
        }
        // weight = d*(code - 8) + 8*d - m. The second part needs only the sum of the inputs.
        if (PART == 1) FOR_UNROLL (short v = 0; v < 32; ++v) kept ^= as_type<int>(wide[v]);
        if (BLOCKS) FOR_UNROLL (ushort j = 0; j < TOKENS/2; ++j) { const int n = lane*(TOKENS/2) + j; if (n < a.N) rest[j] += (8*d - m)*sums[n*blocks + b]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (BLOCKS && lane == 0) rows[row] = d;
        FOR_UNROLL (short v = 0; v < 32; ++v) codes[row*64 + lane*32 + v] = wide[v];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (PART == 1) continue;
        auto inputs = tensor((device int8_t *) x + b*256, dextents<int, 2>(256, 2*TOKENS), array<int, 2>({1, a.K}));
        mm.run(inputs, weights, c);
        if (!BLOCKS) continue;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < c.get_capacity(); ++i) if (i < 64 && c.is_valid_element(i)) sum[i] += rows[c.get_multidimensional_index(i)[0]]*float(c[i]);
    }
    // The codes are no longer needed, so their memory takes the two parts of each result.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * parts = (threadgroup float *) codes;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) if (i < 64 && c.is_valid_element(i)) {
        auto at = c.get_multidimensional_index(i);
        parts[at[1]*ROWS + at[0]] = BLOCKS ? sum[i] : float(c[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (ushort j = 0; j < TOKENS/2; ++j) {
        const int n = lane*(TOKENS/2) + j;
        if (mine && n < a.N) dst[ulong(n)*a.M + ra + row] = (parts[n*ROWS + row] + 256*parts[(TOKENS + n)*ROWS + row])*steps[n]*(BLOCKS ? 1 : scales[ra + row]) + rest[j] + (PART == 1 ? float(kept) : 0.f);
    }
}
template [[host_name("kernel_mp_few_int8_block_q4_K_8")]]  kernel decltype(kernel_mp_few_int8<8, true>)   kernel_mp_few_int8<8, true>;
template [[host_name("kernel_mp_few_int8_block_q4_K_16")]] kernel decltype(kernel_mp_few_int8<16, true>)  kernel_mp_few_int8<16, true>;
template [[host_name("kernel_mp_few_int8_row_q4_K_8")]]    kernel decltype(kernel_mp_few_int8<8, false>)  kernel_mp_few_int8<8, false>;
template [[host_name("kernel_mp_few_int8_row_q4_K_16")]]   kernel decltype(kernel_mp_few_int8<16, false>) kernel_mp_few_int8<16, false>;
template [[host_name("kernel_mp_few_int8_row_r32g2_q4_K_16")]] kernel decltype(kernel_mp_few_int8<16, false, 32, 2>) kernel_mp_few_int8<16, false, 32, 2>;
template [[host_name("kernel_mp_few_int8_row_read_q4_K_16")]] kernel decltype(kernel_mp_few_int8<16, false, 64, 4, 1>) kernel_mp_few_int8<16, false, 64, 4, 1>;
template [[host_name("kernel_mp_few_int8_row_near_q4_K_16")]] kernel decltype(kernel_mp_few_int8<16, false, 64, 4, 2>) kernel_mp_few_int8<16, false, 64, 4, 2>;
template [[host_name("kernel_mp_few_int8_row_unit_q4_K_16")]] kernel decltype(kernel_mp_few_int8<16, false, 64, 4, 3>) kernel_mp_few_int8<16, false, 64, 4, 3>;
#endif

// The third way: the matrix unit reads the packed 4-bit codes from the file's blocks, nothing is unpacked. Needs the 4-bit
// tensors of newer versions of macOS 26. For a block, with the sum s of its 256 codes:
//   out = step*d*(256*high + low - 32768*s) - m*(sum of the rounded inputs)
#if defined(GGML_METAL_HAS_TENSOR) && defined(__HAVE_INT4B_FORMAT_TYPE__)
template<int TOKENS>
kernel void kernel_mp_few_int4(constant mp_int8_args & a [[buffer(0)]], device uchar * w [[buffer(1)]], device uchar * x [[buffer(2)]],
        device const float * steps [[buffer(3)]], device float * dst [[buffer(4)]], device const float * sums [[buffer(6)]],
        threadgroup float * parts [[threadgroup(0)]], threadgroup float2 * rows [[threadgroup(1)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int ROWS = 64;
    const int ra = tg.y*ROWS, blocks = a.K/256, bytes = blocks*int(sizeof(block_q4_K));
    const ushort row = t/2, lane = t%2;
    matmul2d<matmul2d_descriptor(2*TOKENS, ROWS, 256, false, true, true, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    w += ulong(ra)*bytes;
    device const block_q4_K * mine = (device const block_q4_K *)(w + ulong(row)*bytes);
    float sum[64] = {}, rest[TOKENS/2] = {};
    for (int b = 0; b < blocks; ++b) {
        device const block_q4_K & from = mine[b];
        const float d = float(from.d)*(from.scales[0] & 63), m = float(from.dmin)*(from.scales[4] & 63);
        device const uint4 * packed = (device const uint4 *)(from.qs + 64*lane);
        uint4 s = 0;
        FOR_UNROLL (short v = 0; v < 4; ++v) s += (packed[v] & 0x0f0f0f0fu) + ((packed[v] >> 4) & 0x0f0f0f0fu);
        s = (s & 0x00ff00ffu) + ((s >> 8) & 0x00ff00ffu);
        s = (s & 0xffffu) + (s >> 16);
        const uint half_row = s.x + s.y + s.z + s.w, whole = half_row + simd_shuffle_xor(half_row, 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) rows[row] = float2(d, float(whole)*128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto inputs = tensor(x + b*256, dextents<int, 2>(256, 2*TOKENS), array<int, 2>({1, a.K}));
        auto weights = tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(w + ulong(b)*sizeof(block_q4_K) + 16, dextents<int, 2>(256, ROWS), array<int, 2>({1, 2*bytes}));
        auto c = mm.template get_destination_cooperative_tensor<decltype(inputs), decltype(weights), int>();
        mm.run(inputs, weights, c);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < c.get_capacity(); ++i) if (i < 64 && c.is_valid_element(i)) {
            auto at = c.get_multidimensional_index(i);
            const float2 r = rows[at[0]];
            // Only the high digit has the offset, 128 of its steps. So the numbers stay small enough for a float.
            sum[i] += r.x*(float(c[i]) - (at[1] >= TOKENS ? r.y : 0.f));
            if (b == blocks - 1) parts[at[1]*ROWS + at[0]] = sum[i];
        }
        FOR_UNROLL (ushort j = 0; j < TOKENS/2; ++j) { const int n = lane*(TOKENS/2) + j; if (n < a.N) rest[j] += m*sums[n*blocks + b]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (ushort j = 0; j < TOKENS/2; ++j) {
        const int n = lane*(TOKENS/2) + j;
        if (n < a.N) dst[ulong(n)*a.M + ra + row] = (parts[n*ROWS + row] + 256*parts[(TOKENS + n)*ROWS + row])*steps[n] - rest[j];
    }
}
template [[host_name("kernel_mp_few_int4_q4_K_8")]]  kernel decltype(kernel_mp_few_int4<8>)  kernel_mp_few_int4<8>;
template [[host_name("kernel_mp_few_int4_q4_K_16")]] kernel decltype(kernel_mp_few_int4<16>) kernel_mp_few_int4<16>;
#endif
"""

# The fourth way: packed codes again, but inputs as half. Then nothing is cut into digits and no sum of the codes is needed, so the
# usual cores read only the 16 header bytes of each block. Each 256 inputs have their own scale, so half cannot overflow.
# TILE is the number of weight rows of a threadgroup, GROUPS its number of SIMD groups.
HALF = r"""
#if defined(GGML_METAL_HAS_TENSOR) && defined(__HAVE_INT4B_FORMAT_TYPE__)
// One threadgroup of 32 for a block of 256 inputs. info: the scale of the block and the sum of its rounded inputs.
kernel void kernel_mp_halves(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device half2 * out [[buffer(2)]], device float2 * info [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const ulong at = ulong(tg.y)*a.K + tg.x*256;
    x += at; out += at/2;
    float2 v[4];
    FOR_UNROLL (short g = 0; g < 4; ++g) v[g] = float2(x[64*g + lane], x[64*g + 32 + lane]);
    const float4 top = max(max(abs(float4(v[0], v[1])), abs(float4(v[2], v[3]))), 1e-30f);
    const float step = simd_max(max(max(top.x, top.y), max(top.z, top.w)))/256, scale = 1/step;
    float2 total = 0;
    FOR_UNROLL (short g = 0; g < 4; ++g) { const half2 h = half2(v[g]*scale); out[32*g + lane] = h; total += float2(h); }
    const float all = simd_sum(total.x + total.y);
    if (lane == 0) info[tg.y*(a.K/256) + tg.x] = float2(step, all*step);
}

template<int TOKENS, int TILE, int GROUPS>
kernel void kernel_mp_few_half(constant mp_int8_args & a [[buffer(0)]], device uchar * w [[buffer(1)]], device half * x [[buffer(2)]],
        device const float2 * info [[buffer(3)]], device float * dst [[buffer(4)]],
        threadgroup float * parts [[threadgroup(0)]], threadgroup float2 * rows [[threadgroup(1)]], threadgroup float * scales [[threadgroup(2)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int BATCH = 8, THREADS = 32*GROUPS, SHARE = THREADS/TILE, MINE = TOKENS/SHARE;
    const int ra = tg.y*TILE, blocks = a.K/256, bytes = blocks*int(sizeof(block_q4_K));
    const ushort row = t/SHARE, lane = t%SHARE;
    matmul2d<matmul2d_descriptor(TOKENS, TILE, 256, false, true, true, matmul2d_descriptor::mode::multiply), execution_simdgroups<GROUPS>> mm;
    w += ulong(ra)*bytes;
    device const block_q4_K * mine = (device const block_q4_K *)(w + ulong(row)*bytes);
    float sum[32] = {}, rest[MINE] = {};
    for (int first = 0; first < blocks; first += BATCH) {
        const int count = min(BATCH, blocks - first);
        // Scales of the next eight blocks at once, so there are two barriers for eight products.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < count; ++j) {
            device const block_q4_K & from = mine[first + j];
            const float2 r = float2(from.d, from.dmin)*float2(from.scales[0] & 63, from.scales[4] & 63);
            if (lane == 0) rows[j*TILE + row] = r;
            FOR_UNROLL (ushort k = 0; k < MINE; ++k) { const int n = lane*MINE + k; if (n < a.N) rest[k] += r.y*info[n*blocks + first + j].y; }
        }
        for (int i = t; i < TOKENS*count; i += THREADS) scales[i] = i%TOKENS < a.N ? info[(i%TOKENS)*blocks + first + i/TOKENS].x : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < count; ++j) {
            const int b = first + j;
            auto inputs = tensor(x + b*256, dextents<int, 2>(256, a.N), array<int, 2>({1, a.K}));
            auto weights = tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(w + ulong(b)*sizeof(block_q4_K) + 16, dextents<int, 2>(256, TILE), array<int, 2>({1, 2*bytes}));
            auto c = mm.template get_destination_cooperative_tensor<decltype(inputs), decltype(weights), float>();
            mm.run(inputs, weights, c);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < c.get_capacity(); ++i) if (i < 32 && c.is_valid_element(i)) {
                auto at = c.get_multidimensional_index(i);
                sum[i] += rows[j*TILE + at[0]].x*scales[j*TOKENS + at[1]]*c[i];
                if (b == blocks - 1) parts[at[1]*TILE + at[0]] = sum[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (ushort k = 0; k < MINE; ++k) {
        const int n = lane*MINE + k;
        if (n < a.N) dst[ulong(n)*a.M + ra + row] = parts[n*TILE + row] - rest[k];
    }
}
template [[host_name("kernel_mp_few_half_r64g4_q4_K_8")]]   kernel decltype(kernel_mp_few_half<8, 64, 4>)   kernel_mp_few_half<8, 64, 4>;
template [[host_name("kernel_mp_few_half_r64g4_q4_K_16")]]  kernel decltype(kernel_mp_few_half<16, 64, 4>)  kernel_mp_few_half<16, 64, 4>;
template [[host_name("kernel_mp_few_half_r32g2_q4_K_8")]]   kernel decltype(kernel_mp_few_half<8, 32, 2>)   kernel_mp_few_half<8, 32, 2>;
template [[host_name("kernel_mp_few_half_r32g2_q4_K_16")]]  kernel decltype(kernel_mp_few_half<16, 32, 2>)  kernel_mp_few_half<16, 32, 2>;
template [[host_name("kernel_mp_few_half_r32g1_q4_K_16")]]  kernel decltype(kernel_mp_few_half<16, 32, 1>)  kernel_mp_few_half<16, 32, 1>;
template [[host_name("kernel_mp_few_half_r32g1_q4_K_8")]]   kernel decltype(kernel_mp_few_half<8, 32, 1>)   kernel_mp_few_half<8, 32, 1>;
#endif
"""

HASHES = muse.HASHES
FIRST = {"museFew": 9, "museFew3": 3}
MODES = (*FIRST, "museFewRow", "museFewCode")
HOST_CODE = r"""
static bool mp_few_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * w = op->src[0], * x = op->src[1];
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    if (!props->has_tensor || w->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || x->ne[1] < @FIRST@ || x->ne[1] > 16 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        ggml_get_src_scale(op, 0) || ggml_prec_get_src(op, 1) == GGML_PREC_F32 || w->ne[0] < 1024 || w->ne[1] < 256) return false;
    auto pipeline = mp_late_pipeline(ctx, x->ne[1] <= 8 ? "kernel_mp_few_q4_K_8" : "kernel_mp_few_q4_K_16");
    if (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < 128) return false;
    int dims[4] = {int(w->ne[0]), int(op->ne[0]), int(op->ne[1]), 0};
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, 1, (dims[1] + 63)/64, 1, 128, 1, 1);
    return true;
}
"""


# The route for 9 to 16 rows, on top of a fast mode of build_t_muse: that has the test for blocks whose groups share a scale.
# Rounded inputs, steps and sums lie behind the output. The scales of whole weight rows are computed once for each tensor on the
# CPU, as kernel_mp_flat_rows_1 does, into buffers of ggml, so that they stay resident like the weights.
CHECK_HOST = r"""
struct mp_few_plan { size_t inputs, steps, sums, total; };
static bool mp_few_plan_for(const ggml_tensor * op, mp_few_plan & plan) {
    const auto * w = op->src[0], * x = op->src[1];
    if (op->op != GGML_OP_MUL_MAT || !w || !x || w->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        x->ne[1] < 9 || x->ne[1] > 16 || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(op) || op->view_src || ggml_prec_get_src(op, 1) == GGML_PREC_F32 || ggml_get_src_scale(op, 0) ||
        w->ne[0] < 1024 || w->ne[0] > 65536 || w->ne[0] % 256 || w->ne[1] < 256 || w->ne[1] % 64) return false;
    plan.inputs = GGML_PAD(ggml_nbytes(op), 256);
    plan.steps = plan.inputs + size_t(w->ne[0])*32;
    plan.sums = plan.steps + 256;
    plan.total = plan.sums + size_t(w->ne[0])/256*16*2*sizeof(float);
    return true;
}
static size_t mp_few_extra(const ggml_tensor * op) {
    mp_few_plan plan;
    return mp_few_plan_for(op, plan) ? plan.total - ggml_nbytes(op) : 0;
}
// The largest value that the blocks of a weight row can hold, divided by 127.
static float mp_few_row_scale(const uint8_t * blocks, size_t count) {
    float top = 1e-30f;
    for (size_t b = 0; b < count; ++b) {
        const uint8_t * p = blocks + 144*b;         // d, dmin, scales[12], qs[128]
        ggml_fp16_t head[2];
        std::memcpy(head, p, sizeof(head));
        const float d = ggml_fp16_to_fp32(head[0])*(p[4] & 63), m = ggml_fp16_to_fp32(head[1])*(p[8] & 63);
        top = std::max(top, std::max(std::abs(m), std::abs(15*d - m)));
    }
    return top/127;
}
struct mp_few_tables {
    struct entry { uint64_t mark; size_t rows; ggml_tensor at; ggml_metal_buffer_t pool; };
    std::mutex mutex;
    std::map<const void *, entry> known;
    std::vector<ggml_metal_buffer_t> pools;
    size_t used = 0, room = 0;
    ~mp_few_tables() { for (auto * p : pools) ggml_metal_buffer_free(p); }       // before the device, which is older
};
static bool mp_few_scales(ggml_metal_device_t dev, const ggml_tensor * w, ggml_metal_buffer_id & id) {
    static mp_few_tables tables;
    const auto * data = (const uint8_t *) w->data;
    const size_t rows = w->ne[1], count = w->ne[0]/256;
    uint64_t mark = rows*count;                     // another model may be loaded at the same address
    for (size_t i = 0; i < 64; ++i) {
        uint64_t head[2];
        std::memcpy(head, data + rows*count*i/64*144, sizeof(head));
        mark = (mark ^ head[0])*0x9e3779b97f4a7c15ull;
        mark = (mark ^ (mark >> 32) ^ head[1])*0x9e3779b97f4a7c15ull;
    }
    std::lock_guard<std::mutex> lock(tables.mutex);
    auto it = tables.known.find(data);
    if (it == tables.known.end() || it->second.mark != mark) {
        const size_t bytes = GGML_PAD(rows*sizeof(float), 256);
        if (it == tables.known.end() || it->second.rows < rows) {
            if (tables.used + bytes > tables.room) {
                const size_t size = std::max(bytes, size_t(16) << 20);
                auto * pool = ggml_metal_buffer_init(dev, size, true);
                if (!pool) return false;
                if (!ggml_metal_buffer_is_shared(pool)) { ggml_metal_buffer_free(pool); return false; }
                tables.pools.push_back(pool);
                tables.used = 0;
                tables.room = size;
            }
            mp_few_tables::entry e = {};
            e.pool = tables.pools.back();
            e.rows = rows;
            e.at.type = GGML_TYPE_F32;
            e.at.ne[0] = rows; e.at.ne[1] = e.at.ne[2] = e.at.ne[3] = 1;
            e.at.nb[0] = sizeof(float); e.at.nb[1] = e.at.nb[2] = e.at.nb[3] = rows*sizeof(float);
            e.at.data = (char *) ggml_metal_buffer_get_base(e.pool) + tables.used;
            tables.used += bytes;
            it = tables.known.insert_or_assign(data, e).first;
        }
        std::atomic<size_t> next{0};
        std::vector<std::thread> team;
        for (int t = 0; t < 8; ++t) team.emplace_back([&, out = (float *) it->second.at.data] {
            for (size_t from; (from = next.fetch_add(256)) < rows;)
                for (size_t i = from; i < std::min(rows, from + 256); ++i) out[i] = mp_few_row_scale(data + i*count*144, count);
        });
        for (auto & t : team) t.join();
        it->second.mark = mark;
    }
    id = ggml_metal_buffer_get_id(it->second.pool, &it->second.at);
    return true;
}
static bool mp_few_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    mp_few_plan plan;
    if (!ggml_metal_device_get_props(ctx->dev)->has_tensor || !mp_few_plan_for(op, plan) || !mp_muse_uniform(op->src[0])) return false;
    auto digits = mp_late_pipeline(ctx, "@DIGITS@"), matmul = mp_late_pipeline(ctx, "@MATMUL@");
    if (!digits.pipeline || !matmul.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(matmul) < 128) return false;
    ggml_metal_buffer_id scales = {};
    if (@TABLE@ && !mp_few_scales(ctx->dev, op->src[0], scales)) return false;
    int dims[4] = {int(op->src[0]->ne[0]), int(op->ne[0]), int(op->ne[1]), 16};
    const auto dst = ggml_metal_get_buffer_id(op);
    auto at = [&](size_t offset) { auto b = dst; b.offs += offset; return b; };
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, digits);
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 1);
    ggml_metal_encoder_set_buffer(enc, at(plan.inputs), 2);
    ggml_metal_encoder_set_buffer(enc, at(plan.steps), 3);
    ggml_metal_encoder_set_buffer(enc, at(plan.sums), 4);
    ggml_metal_encoder_dispatch_threadgroups(enc, dims[2], 1, 1, 32, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, matmul);
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, at(plan.inputs), 2);
    ggml_metal_encoder_set_buffer(enc, at(plan.steps), 3);
    ggml_metal_encoder_set_buffer(enc, dst, 4);
    if (@TABLE@) ggml_metal_encoder_set_buffer(enc, scales, 5);
    ggml_metal_encoder_set_buffer(enc, at(plan.sums), 6);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 512, 1);
    ggml_metal_encoder_dispatch_threadgroups(enc, 1, dims[1]/64, 1, 128, 1, 1);
    return true;
}
"""
CHECKS = {"museFewRow": ("kernel_mp_digits", "kernel_mp_few_int8_row_q4_K_16", "true"),
          "museFewCode": ("kernel_mp_digits_plus", "kernel_mp_few_int4_q4_K_16", "false")}


def check(src, mode):
    """9 to 16 rows on the matrix unit, on top of a fast mode of build_t_muse."""
    code = CHECK_HOST
    for name, value in zip(("@DIGITS@", "@MATMUL@", "@TABLE@"), CHECKS[mode]):
        code = code.replace(name, value)
    host = replace_once(src[HOST], muse.EXTRA_HEAD, code + muse.EXTRA_HEAD)
    host = replace_once(host, " : mp_muse_extra(op);", " : std::max(mp_muse_extra(op), mp_few_extra(op));")
    host = replace_once(host, muse.CALL, "    if (mp_few_encode(ctx, op)) return 1;\n" + muse.CALL)
    return {**src, HOST: host, MATMUL: src[MATMUL] + INT8}


def few(src, first):
    """Works on any source set based on fastTileChain."""
    host = replace_once(src[HOST], muse.EXTRA_HEAD, HOST_CODE.replace("@FIRST@", str(first)) + muse.EXTRA_HEAD)
    return {**src, HOST: replace_once(host, muse.CALL, "    if (mp_few_encode(ctx, op)) return 1;\n" + muse.CALL), MATMUL: src[MATMUL] + KERNEL}


def patch_sources(raw, mode):
    if mode in CHECKS:
        return check(muse.patch_sources(raw, "museWideWalk"), mode)
    return few(muse.repair(release.patch_sources(raw, "fastTileChain")), FIRST[mode])


def write(src, out):
    """One shader text with stock's kernels for few rows and the new ones."""
    from .t_muse_kernel import join
    src, out = Path(src), Path(out)
    raw = {name: (src / name).read_text() for name in muse.HASHES}
    files = muse.patch_sources(raw, "museWide")          # brings mp_int8_args and the headers of the matrix unit
    files = flat(files)                                  # and this one the scales of whole rows
    files[MATMUL] += KERNEL + INT8 + HALF
    seen = {MATMUL}
    text = join(MATMUL, files, src, seen)
    out.mkdir(parents=True, exist_ok=True)
    (out / "few.metal").write_text(text + join("kernels/mul_mv_mma.metal", files, src, seen | {"kernels/mul_mv_mma.metal"}))


if __name__ == "__main__":
    write(*sys.argv[1:]) if len(sys.argv) == 3 else build_variants(MODES, HASHES, patch_sources)
