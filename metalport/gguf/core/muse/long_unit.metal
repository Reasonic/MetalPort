// Muse's prompts from about 65 tokens on, for a GPU with a matrix unit (from the M5 on): products of INT8 inputs and INT8 weights. The columns with the
// largest inputs are apart, as in long.metal. Fast mode only. Needs Metal 4, elsewhere this file is left out.
//   long_open  opens the loaded weights, order q4.rows32, in threadgroup memory
//   long_unit  has the weights in INT8 in memory, as the other units of the chip read them
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "q4_rows32.metalh"
using mpp::tensor_ops::matmul2d;
using mpp::tensor_ops::matmul2d_descriptor;
#define UNROLL _Pragma("clang loop unroll(full)") for

struct Unit { int K, M, N, most, group, row, pitch, halves, first; };     // M rows from `row` of scales and out on, N tokens, `group` tokens with one list of columns. halves: the result in FP16. first: of all tokens

// T tokens x R rows for S SIMD groups. T is at most `group`. Neighbouring threadgroups share the weights, or the tokens if TOKENS_FIRST.
template<int T, int R, int S, bool TOKENS_FIRST>
kernel void long_unit(constant Unit & a [[buffer(30)]], device char * w [[buffer(1)]], device char * x [[buffer(2)]], device half * apart [[buffer(3)]], device half * large [[buffer(4)]],
        device const float2 * steps [[buffer(5)]], device const float * scales [[buffer(6)]], device float * out [[buffer(7)]],
        uint slot [[threadgroup_position_in_grid]]) {
    constexpr int C = 256;
    const uint across = (a.N + T - 1)/T, down = a.M/R;
    const int row = int(TOKENS_FIRST ? slot%down : slot/across)*R, token = int(TOKENS_FIRST ? slot/down : slot%across)*T, some = min(T, a.N - token);
    w += ulong(row)*a.K; x += ulong(token)*a.K;
    apart += (ulong(token/a.group)*a.M + row)*a.most; large += ulong(token)*a.most;
    steps += token; scales += a.row + row;
    const array<int, 2> wide = {1, a.K}, narrow = {1, a.most};
    const auto shape = dextents<int, 2>(C, some);
    matmul2d<matmul2d_descriptor(T, R, C, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> product;
    auto xs = tensor((device int8_t *) x, shape, wide);
    auto ws = tensor((device int8_t *) w, dextents<int, 2>(C, R), wide);
    auto sum = product.template get_destination_cooperative_tensor<decltype(xs), decltype(ws), int>();
    for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] = 0;
    for (int k = 0; k < a.K; k += C) {
        auto inputs = tensor((device int8_t *) x + k, shape, wide);
        auto weights = tensor((device int8_t *) w + k, dextents<int, 2>(C, R), wide);
        product.run(inputs, weights, sum);
    }
    matmul2d<matmul2d_descriptor(T, R, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> rest;
    const auto few = dextents<int, 2>(64, some);
    auto xl = tensor(large, few, narrow);
    auto wl = tensor(apart, dextents<int, 2>(64, R), narrow);
    auto add = rest.template get_destination_cooperative_tensor<decltype(xl), decltype(wl), float>();
    for (ushort i = 0; i < add.get_capacity(); ++i) if (add.is_valid_element(i)) add[i] = 0;
    for (int k = 0; k < a.most; k += 64) {
        auto inputs = tensor(large + k, few, narrow);
        auto weights = tensor(apart + k, dextents<int, 2>(64, R), narrow);
        rest.run(inputs, weights, add);
    }
    UNROLL (ushort i = 0; i < sum.get_capacity(); ++i) {        // both have the same places in a thread. If a system ever changes that, the test finds no number here
        if (!sum.is_valid_element(i)) continue;
        const auto at = sum.get_multidimensional_index(i), same = add.get_multidimensional_index(i);
        if (int(at[1]) >= some) continue;
        const float y = at[0] == same[0] && at[1] == same[1] ? (float(sum[i])*steps[at[1]].x + add[i]*steps[at[1]].y)*scales[at[0]] : NAN;
        const ulong to = ulong(token + at[1])*a.pitch + a.row + row + at[0];
        if (a.halves) ((device half *) out)[to] = half(y); else out[to] = y;
    }
}
#define SIZE(T, R, S) \
template [[host_name("long_unit_" #T "_" #R "_" #S)]]   kernel decltype(long_unit<T, R, S, false>) long_unit<T, R, S, false>; \
template [[host_name("long_unit_" #T "_" #R "_" #S "t")]] kernel decltype(long_unit<T, R, S, true>) long_unit<T, R, S, true>;
SIZE(256, 32, 4) SIZE(128, 64, 4) SIZE(128, 32, 2) SIZE(64, 64, 2) SIZE(128, 32, 4) SIZE(256, 64, 8) SIZE(64, 32, 1)

// Groups: {tiles of T tokens, rows/32}, 128 threads. So neighbours share the weights, which reads less than sharing the inputs. The first tile begins at token
// a.first, and tokens behind a.N cost time but are not written: the last tokens get a tile of fitting size. LISTS: each 128 tokens have their own list of columns.
// With 4 SIMD groups a lane opens 64 columns of a row.
template<int T, bool LISTS>
kernel void long_open(constant Unit & a [[buffer(30)]], device const uchar * w [[buffer(1)]], device char * x [[buffer(2)]], device half * apart [[buffer(3)]], device half * large [[buffer(4)]],
        device const float2 * steps [[buffer(5)]], device const float * scales [[buffer(6)]], device float * out [[buffer(7)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    constexpr int C = 256, R = 32, SOME = LISTS && T > 128 ? 128 : T;
    threadgroup char4 codes[R*C/4];
    const Rows32 from(w, a.K, 0);
    const int row = tg.y*R, token = a.first + int(tg.x)*T, some = min(T, a.N - token);
    const ushort line = t/4, lane = t%4;
    x += ulong(token)*a.K; large += ulong(token)*a.most; steps += token; scales += a.row + row;
    const array<int, 2> wide = {1, a.K}, narrow = {1, a.most};
    const auto shape = dextents<int, 2>(C, some);
    matmul2d<matmul2d_descriptor(T, R, C, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> product;
    auto weights = tensor((threadgroup int8_t *) codes, dextents<int, 2>(C, R));
    auto xs = tensor((device int8_t *) x, shape, wide);
    auto sum = product.template get_destination_cooperative_tensor<decltype(xs), decltype(weights), int>();
    for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] = 0;
    const float to_codes = 256/scales[line];
    for (int b = 0; b < a.K/C; ++b) {
        const ushort2 p = pace(from.scales(a.row + row + line, b), to_codes);
        device const uint4 * packed = (device const uint4 *) (from.place((a.row + row)/R, b) + lane*1024 + line*32);
        char4 v[16];
        UNROLL (ushort k = 0; k < 8; ++k) {
            const uint word = packed[k/4][k%4];
            v[k] = to_int8(ushort4(as_type<uchar4>(word & 0x0f0f0f0fu)), p); v[k + 8] = to_int8(ushort4(as_type<uchar4>(word >> 4 & 0x0f0f0f0fu)), p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL (ushort k = 0; k < 16; ++k) codes[line*64 + lane*16 + k] = v[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto inputs = tensor((device int8_t *) x + b*C, shape, wide);
        product.run(inputs, weights, sum);
    }
    const auto put = [&](int token_of, int line_of, float y, bool more) {
        const ulong to = ulong(token + token_of)*a.pitch + a.row + row + line_of;
        if (a.halves) { device half * o = (device half *) out + to; *o = half(more ? float(*o) + y : y); } else out[to] = more ? out[to] + y : y;
    };
    if (SOME < T) {
        UNROLL (ushort i = 0; i < sum.get_capacity(); ++i) {
            if (!sum.is_valid_element(i)) continue;
            const auto at = sum.get_multidimensional_index(i);
            if (int(at[1]) < some) put(at[1], at[0], float(sum[i])*steps[at[1]].x*scales[at[0]], false);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    for (int part = 0; part < some; part += SOME) {
        matmul2d<matmul2d_descriptor(SOME, R, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> rest;
        const int tokens = min(SOME, some - part);
        const auto few = dextents<int, 2>(64, tokens);
        device half * xl = large + ulong(part)*a.most, * wl = apart + (ulong((token + part)/a.group)*a.M + row)*a.most;
        auto xt = tensor(xl, few, narrow);
        auto wt = tensor(wl, dextents<int, 2>(64, R), narrow);
        auto add = rest.template get_destination_cooperative_tensor<decltype(xt), decltype(wt), float>();
        for (ushort i = 0; i < add.get_capacity(); ++i) if (add.is_valid_element(i)) add[i] = 0;
        for (int k = 0; k < a.most; k += 64) {
            auto inputs = tensor(xl + k, few, narrow);
            auto columns = tensor(wl + k, dextents<int, 2>(64, R), narrow);
            rest.run(inputs, columns, add);
        }
        UNROLL (ushort i = 0; i < add.get_capacity(); ++i) {
            if (!add.is_valid_element(i)) continue;
            const auto at = add.get_multidimensional_index(i);
            const int n = part + at[1];
            if (int(at[1]) >= tokens) continue;
            float y = add[i]*steps[n].y;
            if (SOME == T) {        // both have the same places in a thread. If a system ever changes that, the test finds no number here
                const auto same = sum.get_multidimensional_index(i);
                y = at[0] == same[0] && at[1] == same[1] ? y + float(sum[i])*steps[n].x : NAN;
            }
            put(n, at[0], y*scales[at[0]], SOME < T);
        }
    }
}
#define OPEN(T) \
template [[host_name("long_open_" #T)]]       kernel decltype(long_open<T, false>) long_open<T, false>; \
template [[host_name("long_open_" #T "_lists")]] kernel decltype(long_open<T, true>) long_open<T, true>;
OPEN(64) OPEN(128) OPEN(192) OPEN(256)
