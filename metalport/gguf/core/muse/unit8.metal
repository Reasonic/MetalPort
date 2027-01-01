// Muse's products for pieces of a prompt in INT8, on chips with a matrix unit (M5). Weights in the order q4.rows32. The steps are in unit.mm and attention.mm.
#include "q4_unit8.metalh"
constant int WIDTH = 6656, INNER = 19968;

// Inputs in INT8 from rows of FP16. 1/length of each row, for inputs that no norm made. Groups: rows, one SIMD group each
kernel void muse_eight_sizes(constant Check & a [[buffer(0)]], device const half4 * x [[buffer(1)]], device float * sizes [[buffer(2)]], constant Inputs8 & o [[buffer(30)]], uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float sum = 0; x += ulong(r)*(o.K/4);
    for (int i = lane; i < o.K/4; i += 32) sum += length_squared(float4(x[i]));
    sum = simd_sum(sum);
    if (lane == 0) sizes[r] = sum > 1e-30f ? 1/sqrt(sum) : 0;
}
// The largest share of each column among the rows of a list, in classes of 1/32 of a power of two. Groups: K/256 x lists, one SIMD group each
kernel void muse_eight_peaks(constant Check & a [[buffer(0)]], device const half4 * x [[buffer(1)]], device const float * sizes [[buffer(2)]], device ushort4 * classes [[buffer(3)]], constant Inputs8 & o [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int from = at.y*o.group, to = min(from + o.group, int(a.rows)), four = at.x*64 + 2*lane;
    float4 top[2] = {0, 0};
    for (int r = from; r < to; ++r) { device const half4 * v = x + ulong(r)*(o.K/4) + four; EACH8 (short i = 0; i < 2; ++i) top[i] = max(top[i], abs(float4(v[i]))*sizes[r]); }
    EACH8 (short i = 0; i < 2; ++i) classes[at.y*(o.K/4) + four + i] = ushort4(clamp(floor(log2(max(top[i], 1e-30f))*32) + 320, 0.f, 511.f));
}
// The columns of the highest classes, as many whole classes as fit, from the lowest column to the highest. bits: one for each column. Groups: lists, one SIMD group each
kernel void muse_eight_pick(device const ushort * classes [[buffer(1)]], device uint * bits [[buffer(2)]], device uint * list [[buffer(3)]], constant Inputs8 & o [[buffer(30)]], uint t [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint counts[512]; const int lines = o.K/32;
    classes += t*o.K; bits += t*lines; list += t*o.most;
    for (int i = lane; i < 512; i += 32) atomic_store_explicit(&counts[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < lines; ++i) atomic_fetch_add_explicit(&counts[classes[32*i + lane]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint limit = 512, total = 0;
    while (limit > 0) { const uint more = atomic_load_explicit(&counts[limit - 1], memory_order_relaxed); if (total + more > uint(o.most)) break; total += more; --limit; }
    uint at = 0;
    for (int i = 0; i < lines; ++i) {
        const uint mine = classes[32*i + lane] >= limit ? 1 : 0, line = simd_or(mine << lane), to = at + simd_prefix_exclusive_sum(mine);
        if (lane == 0) bits[i] = line;
        if (mine) list[to] = 32*i + lane;
        at += simd_sum(mine);
    }
    for (uint i = (at + 31 - lane)/32*32 + lane; i < uint(o.most); i += 32) list[i] = NONE8;
}
// INT8 rows without the columns apart, those in FP16, and the steps of both. Groups: rows, one SIMD group each
kernel void muse_eight_codes(device const half4 * x [[buffer(1)]], device const uint * bits [[buffer(2)]], device const uint * list [[buffer(3)]], device const float * factor [[buffer(4)]], device char4 * codes [[buffer(5)]], device half * large [[buffer(6)]], device float2 * steps [[buffer(7)]],
        constant Inputs8 & o [[buffer(30)]], uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int fours = o.K/4, t = r/o.group;
    x += ulong(r)*fours; codes += ulong(r)*fours; large += ulong(r)*o.most; bits += t*(o.K/32); list += t*o.most;
    auto left = [&](int i) { return select(float4(x[i]), float4(0), bool4(uint4(bits[i/8] >> i%8*4) & uint4(1, 2, 4, 8))); };
    float top = 0, peak = 0;
    for (int i = lane; i < fours; i += 32) { const float4 v = abs(left(i)); top = max(top, max(max(v.x, v.y), max(v.z, v.w))); }
    const float step = max(simd_max(top), 1e-30f)/127, scale = 1/step;
    for (int i = lane; i < fours; i += 32) codes[i] = char4(clamp(rint(left(i)*scale), -127.f, 127.f));
    device const half * one = (device const half *) x;
    for (int i = lane; i < o.most; i += 32) if (list[i] != NONE8) peak = max(peak, abs(float(one[list[i]])));
    peak = max(simd_max(peak), 1e-30f);
    for (int i = lane; i < o.most; i += 32) large[i] = list[i] == NONE8 ? half(0) : half(one[list[i]]/peak);
    if (lane == 0) steps[r] = float2(step, peak)*(o.scaled ? factor[r] : 1.f);
}

#define TILE constant Check & a [[buffer(0)]], constant Inputs8 & o [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
struct Open8 {          // what both products of the feed-forward do with a result. kept: the gate, [row][32]
    threadgroup half * kept; device half * values; device const float2 * steps; threadgroup const float * scales; bool gate;
    void operator()(int r, int c, float sum, float apart) const {
        const float y = (sum*steps[r].x + apart*steps[r].y)*scales[c];
        if (gate) { kept[r*32 + c] = half(clamp(y, -65504.f, 65504.f)); return; }
        const float g = kept[r*32 + c];
        values[r*INNER + c] = half(clamp(g/(1 + exp(-g))*y, -65504.f, 65504.f));
    }
};
template<typename OUT> struct Row8 {
    device OUT * out; int to; device const float2 * steps; threadgroup const float * scales;
    void operator()(int r, int c, float sum, float apart) const { out[r*to + c] = OUT((sum*steps[r].x + apart*steps[r].y)*scales[c]); }
};
// gate, up and silu(gate)*up in FP16. Groups: INNER/32 x tiles of T rows, GROUPS SIMD groups each
template<short T, short GROUPS> kernel void muse_eight_open(device const uchar * gate [[buffer(1)]], device const uchar * up [[buffer(2)]], device char * x [[buffer(3)]], device half * large [[buffer(4)]], device const float2 * steps [[buffer(5)]], device const uint * list [[buffer(6)]], device half * values [[buffer(7)]], TILE) {
    threadgroup char4 codes[32*64]; threadgroup char apart[32*64]; threadgroup float tops[GROUPS][32], scales[32]; threadgroup half kept[T*32];
    const int first = at.y*T, n = min(int(T), int(a.rows) - first); const ulong w = ulong(at.x)*(WIDTH/256*PLACE8);
    x += first*WIDTH; large += first*64; steps += first; values += first*INNER + at.x*32;
    scales8<GROUPS>(gate + w, WIDTH, tops, scales, group, lane);
    product8<T, GROUPS>(gate + w, x, large, list, WIDTH, 64, n, scales, codes, apart, id, Open8{kept, values, steps, scales, true});
    threadgroup_barrier(mem_flags::mem_threadgroup);
    scales8<GROUPS>(up + w, WIDTH, tops, scales, group, lane);
    product8<T, GROUPS>(up + w, x, large, list, WIDTH, 64, n, scales, codes, apart, id, Open8{kept, values, steps, scales, false});
}
// The same in two steps: gate alone, then up times silu(gate). Each needs less of the thread group's memory, so a core can hold more groups at once. Groups: INNER/32 x tiles of T rows
struct Half8 {          // gates: nil, or what an output is multiplied with after silu
    device const half * gates; device half * values; device const float2 * steps; threadgroup const float * scales; bool up;
    void operator()(int r, int c, float sum, float apart) const {
        float y = (sum*steps[r].x + apart*steps[r].y)*scales[c];
        if (up) { const float g = gates[r*INNER + c]; y *= g/(1 + exp(-g)); }
        values[r*INNER + c] = half(clamp(y, -65504.f, 65504.f));
    }
};
template<short T, short GROUPS, bool UP> kernel void muse_eight_half_open(device const uchar * weights [[buffer(1)]], device char * x [[buffer(2)]], device half * large [[buffer(3)]], device const float2 * steps [[buffer(4)]], device const uint * list [[buffer(5)]], device half * gates [[buffer(6)]], device half * values [[buffer(7)]], TILE) {
    threadgroup char4 codes[32*64]; threadgroup char apart[32*64]; threadgroup float tops[GROUPS][32], scales[32];
    const int first = at.y*T, n = min(int(T), int(a.rows) - first); const ulong to = ulong(first)*INNER + at.x*32; weights += ulong(at.x)*(WIDTH/256*PLACE8);
    scales8<GROUPS>(weights, WIDTH, tops, scales, group, lane);
    product8<T, GROUPS>(weights, x + ulong(first)*WIDTH, large + first*64, list, WIDTH, 64, n, scales, codes, apart, id, Half8{gates + to, (UP ? values : gates) + to, steps + first, scales, UP});
}
// A product to rows of OUT: down, and attention's. MOST: columns apart. Groups: outputs/32 x tiles of T rows, GROUPS SIMD groups each
template<short T, short GROUPS, short MOST, typename OUT> kernel void muse_eight_product(device const uchar * weights [[buffer(1)]], device char * x [[buffer(2)]], device half * large [[buffer(3)]], device const float2 * steps [[buffer(4)]], device const uint * list [[buffer(5)]], device OUT * out [[buffer(6)]], TILE) {
    threadgroup char4 codes[32*64]; threadgroup char apart[32*MOST]; threadgroup float tops[GROUPS][32], scales[32];
    const int first = at.y*T, n = min(int(T), int(a.rows) - first); weights += ulong(at.x)*(o.K/256*PLACE8);
    scales8<GROUPS>(weights, o.K, tops, scales, group, lane);
    product8<T, GROUPS>(weights, x + ulong(first)*o.K, large + first*MOST, list + first/o.group*MOST, o.K, MOST, n, scales, codes, apart, id, Row8<OUT>{out + ulong(first)*o.to + at.x*32, o.to, steps + first, scales});
}
#define OPEN(T, GROUPS) template [[host_name("muse_eight_open_" #T)]] kernel decltype(muse_eight_open<T, GROUPS>) muse_eight_open<T, GROUPS>;
#define PRODUCT(NAME, T, GROUPS, MOST, OUT) template [[host_name(NAME #T)]] kernel decltype(muse_eight_product<T, GROUPS, MOST, OUT>) muse_eight_product<T, GROUPS, MOST, OUT>;
#define HALF(NAME, T, GROUPS, UP) template [[host_name(NAME #T)]] kernel decltype(muse_eight_half_open<T, GROUPS, UP>) muse_eight_half_open<T, GROUPS, UP>;
#define SIZE(T, GROUPS) OPEN(T, GROUPS) HALF("muse_eight_gate_", T, GROUPS, false) HALF("muse_eight_up_", T, GROUPS, true) PRODUCT("muse_eight_down_", T, GROUPS, 128, float) PRODUCT("muse_eight_half_", T, GROUPS, 64, half) PRODUCT("muse_eight_float_", T, GROUPS, 64, float)
SIZE(48, 3) SIZE(64, 4) SIZE(96, 4) SIZE(128, 4) SIZE(192, 4) SIZE(256, 4)
