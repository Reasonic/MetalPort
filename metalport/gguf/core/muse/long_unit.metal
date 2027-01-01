// Muse's prompts from about 65 tokens on, for a GPU with a matrix unit (from the M5 on): products of INT8 inputs and INT8 weights. The columns with the
// largest inputs are apart, as in long.metal. Fast mode only. Needs Metal 4, elsewhere this file is left out.
// long_open opens the loaded weights, order q4.rows32, in threadgroup memory. INT8 weights in memory took up to 4 times as long from 512 tokens on (M5).
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "q4_rows32.metalh"
using mpp::tensor_ops::matmul2d;
using mpp::tensor_ops::matmul2d_descriptor;
#define UNROLL _Pragma("clang loop unroll(full)") for

struct Unit { int K, M, N, most, group, row, pitch, halves, first; };     // M rows from `row` of scales and out on, N tokens, `group` tokens with one list of columns. halves: the result in FP16. first: of all tokens

// Groups: {tiles of T tokens, rows/32}, 128 threads. So neighbours share the weights, which reads less than sharing the inputs. The first tile begins at token
// a.first, and tokens behind a.N cost time but are not written: the last tokens get a tile of fitting size. LISTS: each 128 tokens have their own list of columns.
// With 4 SIMD groups a lane opens 64 columns of a row.
template<int T, bool LISTS>
kernel void long_open(constant Unit & a [[buffer(30)]], device const uchar * w [[buffer(1)]], device char * x [[buffer(2)]], device const uint * list [[buffer(3)]], device half * large [[buffer(4)]],
        device const float2 * steps [[buffer(5)]], device const float * scales [[buffer(6)]], device float * out [[buffer(7)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    constexpr int C = 256, R = 32, SOME = LISTS && T > 128 ? 128 : T, MOST = LISTS ? 128 : 64;
    constexpr short LISTS_HERE = (T + SOME - 1)/SOME;
    threadgroup char4 codes[R*C/4], apart[LISTS_HERE][R*MOST/4];         // the columns with large inputs are picked out of the weights while those are open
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
    device const uint * lists[LISTS_HERE];
    ushort next[LISTS_HERE];
    UNROLL (short i = 0; i < LISTS_HERE; ++i) { lists[i] = list + ulong((token + i*SOME)/a.group)*a.most; next[i] = lane; }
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
        // A list is in order, and what it doesn't fill is behind its end
        UNROLL (short i = 0; i < LISTS_HERE; ++i) for (; next[i] < a.most && lists[i][next[i]] < uint(b + 1)*C; next[i] += 4)
            ((threadgroup char *) apart[i])[line*a.most + next[i]] = ((threadgroup const char *) codes)[line*C + lists[i][next[i]]%C];
    }
    UNROLL (short i = 0; i < LISTS_HERE; ++i) for (; next[i] < a.most; next[i] += 4) ((threadgroup char *) apart[i])[line*a.most + next[i]] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
        device half * xl = large + ulong(part)*a.most;
        threadgroup int8_t * wl = (threadgroup int8_t *) apart[part/SOME];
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
