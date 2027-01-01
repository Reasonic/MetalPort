// Muse's attention for chips with a matrix unit (M5), 1 to 16 rows. Weights in the order q4.rows32, text in FP16. The steps are in attention.mm.
#include "q4_unit.metalh"
#include "muse_attention.metalh"
constant ushort GROUPS = 8;
#define PLACES uint tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]
struct mu_size { int inputs, outputs, to; };         // to: values from one row of the result to the next

// A product to rows of FP32. Any matrix whose inputs are a multiple of 256 and outputs a multiple of 32, also the draft's. Groups: outputs/32 of 256
kernel void mu_unit_product(device const uchar * weights [[buffer(1)]], device const half * x [[buffer(2)]], device const float * factor [[buffer(3)]], device float * out [[buffer(4)]], constant mu_size & o [[buffer(30)]], PLACES) {
    threadgroup float part[GROUPS*MOST]; device const uchar * w[1] = {weights + ulong(tg)*(o.inputs/256*PLACE)};
    product<1, GROUPS>(w, x, o.inputs, 0, o.inputs/64, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*GROUPS) { float v = 0; EVERY (ushort g = 0; g < GROUPS; ++g) v += part[g*MOST + i]; out[i/32*o.to + tg*32 + i%32] = v*factor[i/32]; }
}
// The same for pieces of a prompt, 32 rows a thread group, or 16 for what is left, to rows of OUT. Groups: outputs/32 x pieces of that many rows, 256 each
template<ushort HALVES, typename OUT> kernel void mu_unit_rows(device const uchar * weights [[buffer(1)]], device const half * x [[buffer(2)]], device const float * factor [[buffer(3)]], device OUT * out [[buffer(4)]], constant mu_size & o [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[GROUPS*HALVES*MOST]; const int first = at.y*HALVES*16;
    product_rows<HALVES, GROUPS>(weights + ulong(at.x)*(o.inputs/256*PLACE), x + first*o.inputs, o.inputs, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < HALVES*MOST; i += 32*GROUPS) { float v = 0; EVERY (ushort g = 0; g < GROUPS; ++g) v += part[g*HALVES*MOST + i]; out[(first + i/32)*o.to + at.x*32 + i%32] = OUT(v*factor[first + i/32]); }
}
#define MU_ROWS(NAME, HALVES, OUT) template [[host_name(NAME)]] kernel decltype(mu_unit_rows<HALVES, OUT>) mu_unit_rows<HALVES, OUT>;
MU_ROWS("mu_unit_rows_half_16", 1, half) MU_ROWS("mu_unit_rows_half_32", 2, half) MU_ROWS("mu_unit_rows_float_16", 1, float) MU_ROWS("mu_unit_rows_float_32", 2, float)
// Values, straight to the store of the chat in Check. Groups: 8 of 256
kernel void mu_unit_value(constant Check & a [[buffer(0)]], device const uchar * weights [[buffer(1)]], device const half * x [[buffer(2)]], device const float * factor [[buffer(3)]], device const mu_block * table [[buffer(4)]], constant mu_attend_args & o [[buffer(30)]], PLACES) {
    threadgroup float part[GROUPS*MOST]; device const uchar * w[1] = {weights + ulong(tg)*(26*PLACE)}; x += a.row*6656; factor += a.row;
    product<1, GROUPS>(w, x, 6656, 0, 104, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*GROUPS) { float v = 0; EVERY (ushort g = 0; g < GROUPS; ++g) v += part[g*MOST + i]; const int token = a.stored + i/32; table[token/MU_BLOCK].at[o.at + ((2 + tg/4)*MU_BLOCK + token%MU_BLOCK)*128 + tg%4*32 + i%32] = half(v*factor[i/32]); }
}
// Keys: a thread group has a whole head, so it also norms, turns and stores them. Two SIMD groups for each 32 outputs. Groups: 2 of 256
kernel void mu_unit_key(constant Check & a [[buffer(0)]], device const uchar * weights [[buffer(1)]], device const half * x [[buffer(2)]], device const float * norm [[buffer(3)]], device const Line * lines [[buffer(4)]], device const mu_block * table [[buffer(5)]], constant mu_attend_args & o [[buffer(30)]], PLACES) {
    threadgroup float part[GROUPS*MOST]; const ushort quarter = group/2; device const uchar * w[1] = {weights + ulong(tg*4 + quarter)*(26*PLACE)}; x += a.row*6656;
    product<1, 2>(w, x, 6656, 0, 104, part + quarter*2*MOST, group%2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short r = group; r < rows; r += GROUPS) {          // the norm takes the text's factor out again
        float4 k = 0; EVERY (short q = 0; q < 4; ++q) k[q] = part[q*2*MOST + r*32 + lane] + part[(q*2 + 1)*MOST + r*32 + lane];       // value q*32 + lane
        const float f = 1/sqrt(simd_sum(dot(k, k))/128 + MU_EPS); const int token = a.stored + r; device half * to = table[token/MU_BLOCK].at + o.at + (tg*MU_BLOCK + token%MU_BLOCK)*128;
        EVERY (short q = 0; q < 4; ++q) { const short i = q*32 + lane; const float y = k[q]*f*norm[i], z = simd_shuffle_xor(y, 1); const float2 t = o.window ? mu_turn(a.first + lines[r].depth, i/2) : float2(1, 0); to[i] = half(i & 1 ? z*t.y + y*t.x : y*t.x - z*t.y); }
    }
}
// Attention: a SIMD group has the 16 heads of one row that share a head of keys, and takes the stored tokens in chunks of 32. Questions stay in the unit's registers, weights go through thread group memory.
// HALF: weights of the softmax in FP16. exp of a score can be e^43.8, which FP16 cannot hold, so each question has a base that is taken off first. It rises only when a score is more than 8 above it,
// and then what was added up so far shrinks with it. The sums themselves are FP32.
// Groups: parts of the text, heads of keys, rows.
constant float MU_ROOT = 0.08838834764831845f;       // 1/sqrt(128)
template<typename W, bool RELAX, typename Q> kernel void mu_unit_attend(constant Check & t [[buffer(0)]], device const Q * q [[buffer(1)]], device const float * norm [[buffer(2)]], device const Line * lines [[buffer(3)]], device const mu_block * table [[buffer(4)]],
        device half * out [[buffer(5)]], device float * ends [[buffer(6)]], constant mu_attend_args & a [[buffer(30)]], ushort3 at [[threadgroup_position_in_grid]], ushort3 of [[threadgroups_per_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr bool HALF = is_same_v<W, half>, PROMPT = is_same_v<Q, half>;          // a piece of a prompt: questions in FP16, always a chain, and any number of rows
    threadgroup W part[16*32]; threadgroup float last[16*32], scale[16]; threadgroup float2 turn[64];
    const int row = at.z, stored = t.stored, position = t.first + (PROMPT ? row : int(lines[row].depth)), last_one = stored + (PROMPT ? row + 1 : rows); q += (row*32 + at.y*16)*128;
    EVERY (short i = 0; i < 16; ++i) { const float4 x = float4(((device const vec<Q, 4> *) (q + i*128))[lane]); const float f = 1/sqrt(simd_sum(dot(x, x))/128 + MU_EPS); if (lane == 0) scale[i] = f; }
    EVERY (short i = 0; i < 2; ++i) turn[i*32 + lane] = a.window ? mu_turn(position, i*32 + lane) : float2(1, 0);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    matmul2d<matmul2d_descriptor(16, 32, 128, false, true, RELAX, matmul2d_descriptor::mode::multiply), execution_simdgroup> look;
    matmul2d<matmul2d_descriptor(16, 128, 32, false, false, RELAX, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> take;
    auto ask = look.template get_left_input_cooperative_tensor<half, half, float>();
    EVERY (ushort i = 0; i < ask.get_capacity(); ++i) if (ask.is_valid_element(i)) {
        const auto e = ask.get_multidimensional_index(i); const int c = e[0], h = e[1], p = c & ~1; device const Q * from = q + h*128;
        const float2 x = float2(from[p], from[p + 1])*float2(norm[p], norm[p + 1])*scale[h], r = turn[p/2]; ask[i] = half(c & 1 ? x.x*r.y + x.y*r.x : x.x*r.x - x.y*r.y);
    }
    auto any = tensor(out, dextents<int, 2>(128, 32)); auto weights = tensor((threadgroup W *) part, dextents<int, 2>(32, 16));
    auto y = look.template get_destination_cooperative_tensor<decltype(ask), decltype(any), float>(), total = look.template get_destination_cooperative_tensor<decltype(ask), decltype(any), float>();
    auto res = take.template get_destination_cooperative_tensor<decltype(weights), decltype(any), float>();
    EVERY (ushort i = 0; i < total.get_capacity(); ++i) if (total.is_valid_element(i)) total[i] = 0;
    EVERY (ushort i = 0; i < res.get_capacity(); ++i) if (res.is_valid_element(i)) res[i] = 0;
    float base[16]; EVERY (short h = 0; h < 16; ++h) base[h] = HALF ? -INFINITY : 0;
    const mu_seen seen = {a.window ? max(0, position + 1 - a.window) : 0, stored, row, rows, PROMPT ? 0 : lines[row].sees, PROMPT};
    for (int c = seen.from/32 + at.x; c*32 < last_one; c += of.x) {
        device half * k = table[c/(MU_BLOCK/32)].at + a.at + (at.y*MU_BLOCK + c%(MU_BLOCK/32)*32)*128;
        auto keys = tensor(k, dextents<int, 2>(128, 32)), values = tensor(k + 2*MU_BLOCK*128, dextents<int, 2>(128, 32));
        look.run(ask, keys, y);
        bool high = false;
        EVERY (ushort i = 0; i < y.get_capacity(); ++i) if (y.is_valid_element(i)) { const auto e = y.get_multidimensional_index(i); const float v = seen(c*32 + int(e[0])) ? y[i]*MU_ROOT : -INFINITY; y[i] = v; high |= v > base[int(e[1])] + 8; }
        if (HALF && simd_any(high)) {
            float top[16], less[16]; EVERY (short h = 0; h < 16; ++h) top[h] = -INFINITY;
            EVERY (ushort i = 0; i < y.get_capacity(); ++i) if (y.is_valid_element(i)) { const int h = y.get_multidimensional_index(i)[1]; top[h] = max(top[h], float(y[i])); }
            for (short h = 0; h < 16; ++h) { const float m = simd_max(top[h]); less[h] = 1; if (m > base[h] + 8) { less[h] = exp(base[h] - m); base[h] = m; } }
            EVERY (ushort i = 0; i < total.get_capacity(); ++i) if (total.is_valid_element(i)) total[i] *= less[int(total.get_multidimensional_index(i)[1])];
            EVERY (ushort i = 0; i < res.get_capacity(); ++i) if (res.is_valid_element(i)) res[i] *= less[int(res.get_multidimensional_index(i)[1])];
        }
        EVERY (ushort i = 0; i < y.get_capacity(); ++i) if (y.is_valid_element(i)) { const auto e = y.get_multidimensional_index(i); const float b = base[int(e[1])], v = b == -INFINITY ? 0 : exp(y[i] - b); total[i] += v; part[int(e[1])*32 + int(e[0])] = W(v); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        take.run(weights, values, res);
    }
    EVERY (ushort i = 0; i < total.get_capacity(); ++i) if (total.is_valid_element(i)) { const auto e = total.get_multidimensional_index(i); last[int(e[1])*32 + int(e[0])] = total[i]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int place = (row*32 + at.y*16)*of.x + at.x;           // [row][head][part]
    EVERY (short h = 0; h < 16; ++h) { const float s = simd_sum(last[h*32 + lane]); if (lane == 0) { scale[h] = s > 0 ? 1/s : 0; ends[place + h*of.x] = s > 0 ? s*exp(base[h]) : 0; } }       // below e^44 times the tokens
    simdgroup_barrier(mem_flags::mem_threadgroup);
    EVERY (ushort i = 0; i < res.get_capacity(); ++i) if (res.is_valid_element(i)) { const auto e = res.get_multidimensional_index(i); const int h = e[1]; out[(place + h*of.x)*128 + int(e[0])] = half(res[i]*scale[h]); }
}
template [[host_name("mu_unit_attend")]] kernel decltype(mu_unit_attend<half, true, float>) mu_unit_attend<half, true, float>;
template [[host_name("mu_unit_attend_32")]] kernel decltype(mu_unit_attend<float, true, float>) mu_unit_attend<float, true, float>;
template [[host_name("mu_unit_prompt_attend")]] kernel decltype(mu_unit_attend<half, true, half>) mu_unit_attend<half, true, half>;
