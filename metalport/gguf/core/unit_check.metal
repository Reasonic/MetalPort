// Products of known numbers on the matrix unit, for the check at the engine's start: see unit_check.h. Each kernel has the descriptors, number types and ways of loading of the kernels that it stands for.
#include "q4_unit.metalh"

// Unit, for all kernels with q4_unit.metalh, q3_even.metalh and qwen4/unit.metalh: 16 rows of x times 32 outputs of w, 32 inputs each, in FP16
enum { OURS, EACH, TURNED };
template<int LOAD> kernel void unit_check_hands(device const half * x [[buffer(1)]], device const half * w [[buffer(2)]], device float * out [[buffer(3)]]) {
    Unit unit;
    auto l = unit.get_left_input_cooperative_tensor<half, half, float>();
    auto r = unit.get_right_input_cooperative_tensor<half, half, float>();
    auto c = unit.get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    if (LOAD == EACH) {
        EVERY (ushort i = 0; i < l.get_capacity(); ++i) if (l.is_valid_element(i)) { const auto at = l.get_multidimensional_index(i); l[i] = x[int(at[1])*32 + int(at[0])]; }
        EVERY (ushort i = 0; i < r.get_capacity(); ++i) if (r.is_valid_element(i)) { const auto at = r.get_multidimensional_index(i); r[i] = w[int(at[1])*32 + int(at[0])]; }
    } else {
        if (l.get_capacity() != 16 || r.get_capacity() != 32 || c.get_capacity() != 16) return;         // out keeps what is no number
        ushort column[2], to[4];
        EVERY (ushort i = 0; i < 4; ++i) to[i] = r.get_multidimensional_index(ushort(4*i))[1];
        EVERY (ushort i = 0; i < 2; ++i) column[i] = r.get_multidimensional_index(ushort(16*i))[0];
        EVERY (ushort k = 0; k < 4; ++k) {
            const auto at = l.get_multidimensional_index(ushort(4*k)); const half4 n = *(device const half4 *) (x + int(at[1])*32 + int(at[0]));
            EVERY (ushort e = 0; e < 4; ++e) l[4*k + e] = n[LOAD == TURNED ? 3 - e : e];
        }
        EVERY (ushort j = 0; j < 2; ++j) EVERY (ushort i = 0; i < 4; ++i) { const half4 n = *(device const half4 *) (w + to[i]*32 + column[j]); EVERY (ushort e = 0; e < 4; ++e) r[16*j + 4*i + e] = n[e]; }
    }
    EVERY (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
    unit.run(l, r, c);
    EVERY (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) { const auto at = c.get_multidimensional_index(i); out[int(at[1])*32 + int(at[0])] = c[i]; }
}
template [[host_name("unit_check_hands")]] kernel decltype(unit_check_hands<OURS>) unit_check_hands<OURS>;
template [[host_name("unit_check_hands_each")]] kernel decltype(unit_check_hands<EACH>) unit_check_hands<EACH>;
template [[host_name("unit_check_hands_turned")]] kernel decltype(unit_check_hands<TURNED>) unit_check_hands<TURNED>;

// Tiles of T rows and 32 outputs on GROUPS SIMD groups, for q4_unit8.metalh and muse/long_unit.metal: INT8 times INT8, 256 inputs, and the columns apart, FP16 times INT8, 64 inputs. As there, the second product's places are
// taken from the first one's, or there is no number
template<short T, short GROUPS> kernel void unit_check_tile(device int8_t * x [[buffer(1)]], device const int8_t * w [[buffer(2)]], device half * few [[buffer(3)]], device const int8_t * v [[buffer(4)]],
        device float * out [[buffer(5)]], ushort id [[thread_index_in_threadgroup]]) {
    threadgroup int8_t codes[32*256], apart[32*64];
    for (int i = id; i < 32*256; i += GROUPS*32) codes[i] = w[i];
    for (int i = id; i < 32*64; i += GROUPS*32) apart[i] = v[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    matmul2d<matmul2d_descriptor(T, 32, 256, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<GROUPS>> wide;
    matmul2d<matmul2d_descriptor(T, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<GROUPS>> narrow;
    const array<int, 2> far = {1, 256}, near = {1, 64};
    auto inputs = tensor(x, dextents<int, 2>(256, T), far); auto weights = tensor((threadgroup int8_t *) codes, dextents<int, 2>(256, 32));
    auto xs = tensor(few, dextents<int, 2>(64, T), near); auto ws = tensor((threadgroup int8_t *) apart, dextents<int, 2>(64, 32), near);
    auto sum = wide.template get_destination_cooperative_tensor<decltype(inputs), decltype(weights), int>();
    auto more = narrow.template get_destination_cooperative_tensor<decltype(xs), decltype(ws), float>();
    for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] = 0;
    for (ushort i = 0; i < more.get_capacity(); ++i) if (more.is_valid_element(i)) more[i] = 0;
    wide.run(inputs, weights, sum);
    narrow.run(xs, ws, more);
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (!sum.is_valid_element(i)) continue;
        const auto at = sum.get_multidimensional_index(i), same = more.get_multidimensional_index(i);
        device float * to = out + (int(at[1])*32 + int(at[0]))*2;
        to[0] = float(sum[i]); to[1] = at[0] == same[0] && at[1] == same[1] ? more[i] : float(NAN);
    }
}
#define TILE(T, GROUPS) template [[host_name("unit_check_tile_" #T)]] kernel decltype(unit_check_tile<T, GROUPS>) unit_check_tile<T, GROUPS>;
TILE(48, 3) TILE(64, 4) TILE(80, 5) TILE(96, 3) TILE(128, 4) TILE(144, 3) TILE(160, 5) TILE(192, 4) TILE(224, 7) TILE(240, 5) TILE(256, 4)

// Both products of muse/attention_unit.metal: 16 questions times 32 keys of 128 numbers, then 16 rows of 32 parts, in FP16 and in FP32, times the values (here the same numbers as the keys)
kernel void unit_check_look(device const half * q [[buffer(1)]], device half * keys [[buffer(2)]], device const half * parts [[buffer(3)]], device float * out [[buffer(4)]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half small[16*32]; threadgroup float large[16*32];
    EVERY (short i = 0; i < 16; ++i) { small[i*32 + lane] = parts[i*32 + lane]; large[i*32 + lane] = parts[i*32 + lane]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    matmul2d<matmul2d_descriptor(16, 32, 128, false, true, true, matmul2d_descriptor::mode::multiply), execution_simdgroup> look;
    matmul2d<matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> take;
    auto ask = look.get_left_input_cooperative_tensor<half, half, float>();
    EVERY (ushort i = 0; i < ask.get_capacity(); ++i) if (ask.is_valid_element(i)) { const auto at = ask.get_multidimensional_index(i); ask[i] = q[int(at[1])*128 + int(at[0])]; }
    auto any = tensor(keys, dextents<int, 2>(128, 32)); auto halves = tensor((threadgroup half *) small, dextents<int, 2>(32, 16)); auto floats = tensor((threadgroup float *) large, dextents<int, 2>(32, 16));
    auto y = look.get_destination_cooperative_tensor<decltype(ask), decltype(any), float>();
    auto a = take.get_destination_cooperative_tensor<decltype(halves), decltype(any), float>();
    auto b = take.get_destination_cooperative_tensor<decltype(floats), decltype(any), float>();
    EVERY (ushort i = 0; i < a.get_capacity(); ++i) if (a.is_valid_element(i)) a[i] = 0;
    EVERY (ushort i = 0; i < b.get_capacity(); ++i) if (b.is_valid_element(i)) b[i] = 0;
    look.run(ask, any, y); take.run(halves, any, a); take.run(floats, any, b);
    EVERY (ushort i = 0; i < y.get_capacity(); ++i) if (y.is_valid_element(i)) { const auto at = y.get_multidimensional_index(i); out[int(at[1])*32 + int(at[0])] = y[i]; }
    EVERY (ushort i = 0; i < a.get_capacity(); ++i) if (a.is_valid_element(i)) { const auto at = a.get_multidimensional_index(i); out[16*32 + int(at[1])*128 + int(at[0])] = a[i]; }
    EVERY (ushort i = 0; i < b.get_capacity(); ++i) if (b.is_valid_element(i)) { const auto at = b.get_multidimensional_index(i); out[16*160 + int(at[1])*128 + int(at[0])] = b[i]; }
}
