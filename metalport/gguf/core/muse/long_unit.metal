// Muse's prompts from about 65 tokens on, for a GPU with a matrix unit (from the M5 on): products of INT8 inputs and INT8 weights, both in memory as the other
// units of the chip read them. The columns with the largest inputs are apart, as in long.metal. Fast mode only. Needs Metal 4, elsewhere this file is left out.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using mpp::tensor_ops::matmul2d;
using mpp::tensor_ops::matmul2d_descriptor;
#define UNROLL _Pragma("clang loop unroll(full)") for

struct Unit { int K, M, N, most, group, row, pitch, halves; };      // M rows from `row` of scales and out on, N tokens, `group` tokens with one list of columns. halves: the result in FP16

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
