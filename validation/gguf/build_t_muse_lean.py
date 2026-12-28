"""museLean: the numbers of museWide with less work after every 256 columns. NOT bit-exact, fast mode only.

museWide scales the sums of every 256 columns on their own, and on an M5 those steps cost about 18 of its 45 ms for a product of
19,968 x 6,656 x 2,048. A weight is d*(code - 8) + (8*d - m), so
  out = sum over blocks of step*d*(codes x inputs)  +  sum over blocks of (8*d - m)*(step*sum of the rounded inputs)
The second sum is a product of its own with one column for each block, 1/256 of the work, so it is done once at the end in
floating point. The first keeps one multiply and one addition for each output and block, and the steps of the tokens wait in
threadgroup memory.

A first version kept the place of each of its 64 outputs in an array and needed 104 to 123 ms where museWide needs 41 to 45, on an
M5 with 10 cores. This version looks the places up each time, as museWide does. It has not run on a GPU.

Kernels only, for t_muse_kernel.py.
"""
from .build_prefill_v2 import MATMUL

KERNELS = r"""
#ifdef GGML_METAL_HAS_TENSOR
// 8*d - m of every block of a weight row
kernel void kernel_mp_lean_rows(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device float * offsets [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    const int blocks = a.K/256;
    for (int b = 0; b < blocks; ++b) {
        device const block_q4_K & from = w[ulong(row)*blocks + b];
        offsets[ulong(row)*blocks + b] = 8*float(from.d)*(from.scales[0] & 63) - float(from.dmin)*(from.scales[4] & 63);
    }
}

// As kernel_mp_muse_inputs for museWide, but the steps and the scaled sums of the rounded inputs lie apart.
kernel void kernel_mp_lean_inputs(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device char2 * out [[buffer(2)]], device float * steps [[buffer(3)]], device float * sums [[buffer(4)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int blocks = a.K/256;
    x += ulong(n)*a.K;
    out += ulong(n)*(a.K/2);
    for (int b = 0; b < blocks; ++b, x += 256, out += 128) {
        float2 v[4], top = 0, total = 0;
        FOR_UNROLL (short c = 0; c < 4; ++c) {
            v[c] = float2(x[64*c + lane], x[64*c + 32 + lane]);
            top = max(top, abs(v[c]));
        }
        const float limit = simd_max(max(top.x, top.y)), step = limit > 1e-30f ? limit/127 : 1;
        FOR_UNROLL (short c = 0; c < 4; ++c) {
            const float2 q = clamp(rint(v[c]/step), -127.f, 127.f);
            total += q;
            out[32*c + lane] = char2(q);
        }
        const float sum = simd_sum(total.x + total.y);
        if (lane == 0) { steps[ulong(n)*blocks + b] = step; sums[ulong(n)*blocks + b] = step*sum; }
    }
}

kernel void kernel_mp_lean_matmul(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device char * x [[buffer(2)]], device const float * steps [[buffer(3)]], device float * dst [[buffer(4)]],
        device float * offsets [[buffer(5)]], device float * sums [[buffer(6)]],
        threadgroup char4 * codes [[threadgroup(0)]], threadgroup float * scales [[threadgroup(1)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int ROWS = 64, TOKENS = 128;
    const uint across = (uint(a.N) + TOKENS - 1)/TOKENS, down = uint(a.M)/ROWS, slot = tg.y*across + tg.x;
    const int ra = slot%down*ROWS, rb = slot/down*TOKENS, blocks = a.K/256;
    const ushort row = t/2, lane = t%2;
    w += ulong(ra + row)*blocks;
    x += ulong(rb)*a.K;
    dst += ulong(rb)*a.M + ra;
    steps += ulong(rb)*blocks;
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, 256, false, true, true, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto weights = tensor((threadgroup int8_t *) codes, dextents<int, 2>(256, ROWS));
    auto shape = tensor((device int8_t *) x, dextents<int, 2>(256, a.N - rb), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), int>();
    threadgroup float * token_steps = scales + ROWS;        // 64 row scales, then 128 token steps
    const bool here = rb + int(t) < a.N;
    float sum[128] = {};
    for (int b = 0; b < blocks; ++b) {
        device const block_q4_K & from = w[b];
        const float d = float(from.d)*(from.scales[0] & 63), token_step = here ? steps[t*blocks + b] : 0;
        device const uint4 * packed = (device const uint4 *)(from.qs + 64*lane);
        char4 wide[32];
        FOR_UNROLL (short v = 0; v < 16; ++v) {
            const uint four = packed[v/4][v%4];
            const char4 lo = char4(as_type<uchar4>(four & 0x0f0f0f0fu)) - 8, hi = char4(as_type<uchar4>((four >> 4) & 0x0f0f0f0fu)) - 8;
            wide[2*v] = char4(lo.x, hi.x, lo.y, hi.y);
            wide[2*v + 1] = char4(lo.z, hi.z, lo.w, hi.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) scales[row] = d;
        token_steps[t] = token_step;
        FOR_UNROLL (short v = 0; v < 32; ++v) codes[row*64 + lane*32 + v] = wide[v];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto inputs = tensor((device int8_t *) x + b*256, dextents<int, 2>(256, a.N - rb), array<int, 2>({1, a.K}));
        mm.run(inputs, weights, c);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < c.get_capacity(); ++i) if (i < 128 && c.is_valid_element(i)) {
            auto at = c.get_multidimensional_index(i);
            sum[i] = fma(scales[at[0]]*token_steps[at[1]], float(c[i]), sum[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) if (i < 128 && c.is_valid_element(i)) {
        auto at = c.get_multidimensional_index(i);
        if (rb + int(at[1]) < a.N) dst[ulong(at[1])*a.M + at[0]] = sum[i];
    }
    threadgroup_barrier(mem_flags::mem_device);
    // The part that needs only the sums of the inputs. Its outputs may lie in other threads, so it is added in memory.
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> last;
    auto totals = tensor(sums + ulong(rb)*blocks, dextents<int, 2>(blocks, a.N - rb), array<int, 2>({1, blocks}));
    auto shifts = tensor(offsets + ulong(ra)*blocks, dextents<int, 2>(blocks, ROWS), array<int, 2>({1, blocks}));
    auto more = last.template get_destination_cooperative_tensor<decltype(totals), decltype(shifts), float>();
    last.run(totals, shifts, more);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < more.get_capacity(); ++i) {
        if (i >= 128 || !more.is_valid_element(i)) continue;
        auto at = more.get_multidimensional_index(i);
        if (rb + int(at[1]) < a.N) dst[ulong(at[1])*a.M + at[0]] += more[i];
    }
}
#endif
"""


def lean(src):
    src[MATMUL] += KERNELS
    return src
