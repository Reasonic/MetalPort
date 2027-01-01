// Muse's feed-forward and its output table on chips with a matrix unit (M5): checks of 1 to 16 rows, and below the feed-forward for pieces of a prompt. Weights in the order q4.rows32, inputs in FP16.
#include "q4_unit.metalh"
constant int WIDTH = 6656, INNER = 19968, TOKENS = 202048;
constant float SCALE = 0.1961161345243454f, CAP = 20;
#define PLACES uint tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]]
constant ushort GROUPS = 8;

// gate, up and silu(gate)*up in FP16 without a factor: feed.mm says why the values fit. Groups: INNER/32 of 256
kernel void muse_unit_open(device const uchar * gate [[buffer(1)]], device const uchar * up [[buffer(2)]], device const half * x [[buffer(3)]], device const float * factor [[buffer(4)]], device half * values [[buffer(5)]], PLACES) {
    threadgroup float part[GROUPS*2*MOST];
    device const uchar * w[2] = {gate + ulong(tg)*(WIDTH/256*PLACE), up + ulong(tg)*(WIDTH/256*PLACE)};
    product<2, GROUPS>(w, x, WIDTH, 0, WIDTH/64, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*GROUPS) {
        float2 v = 0;
        EVERY (ushort g = 0; g < GROUPS; ++g) v += float2(part[g*2*MOST + i], part[(g*2 + 1)*MOST + i]);
        v *= factor[i/32];
        values[i/32*INNER + tg*32 + i%32] = half(clamp(v.x/(1 + exp(-v.x))*v.y, -65504.0f, 65504.0f));
    }
}
// down. Groups: WIDTH/32 of 256
kernel void muse_unit_down(device const uchar * down [[buffer(1)]], device const half * x [[buffer(2)]], device float * owed [[buffer(3)]], PLACES) {
    threadgroup float part[GROUPS*MOST];
    device const uchar * w[1] = {down + ulong(tg)*(INNER/256*PLACE)};
    product<1, GROUPS>(w, x, INNER, 0, INNER/64, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*GROUPS) { float v = 0; EVERY (ushort g = 0; g < GROUPS; ++g) v += part[g*MOST + i]; owed[i/32*WIDTH + tg*32 + i%32] = v; }
}
// The output table with the soft limit, or the plain product. Groups: TOKENS/32 of 256
kernel void muse_unit_table(device const uchar * table [[buffer(1)]], device const half * x [[buffer(2)]], device const float * factor [[buffer(3)]], device float * scores [[buffer(4)]], constant uint & raw [[buffer(30)]], PLACES) {
    threadgroup float part[GROUPS*MOST];
    device const uchar * w[1] = {table + ulong(tg)*(WIDTH/256*PLACE)};
    product<1, GROUPS>(w, x, WIDTH, 0, WIDTH/64, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*GROUPS) {
        float v = 0;
        EVERY (ushort g = 0; g < GROUPS; ++g) v += part[g*MOST + i];
        v *= factor[i/32];
        scores[i/32*TOKENS + tg*32 + i%32] = raw ? v : CAP*precise::tanh(v*(SCALE/CAP));
    }
}

// The same feed-forward for pieces of a prompt, 32 rows a thread group, or 16 for what is left. Groups: outputs/32 x pieces of that many rows, 256 each
#define TILE uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]]
// gate alone, then up times silu(gate), both in FP16. In one step they would need the sums of both at once, with room for only half the SIMD groups: 10% slower.
template<ushort HALVES, bool UP> kernel void muse_unit_rows_open(device const uchar * weights [[buffer(1)]], device const half * x [[buffer(2)]], device const float * factor [[buffer(3)]], device half * gate [[buffer(4)]], device half * values [[buffer(5)]], TILE) {
    threadgroup float part[GROUPS*HALVES*MOST];
    const int first = at.y*HALVES*16;
    product_rows<HALVES, GROUPS>(weights + ulong(at.x)*(WIDTH/256*PLACE), x + first*WIDTH, WIDTH, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < HALVES*MOST; i += 32*GROUPS) {
        float v = 0;
        EVERY (ushort g = 0; g < GROUPS; ++g) v += part[g*HALVES*MOST + i];
        v *= factor[first + i/32];
        const int place = (first + i/32)*INNER + at.x*32 + i%32;
        if (UP) { const float g = gate[place]; v *= g/(1 + exp(-g)); }
        (UP ? values : gate)[place] = half(clamp(v, -65504.0f, 65504.0f));
    }
}
template<ushort HALVES> kernel void muse_unit_rows_down(device const uchar * down [[buffer(1)]], device const half * x [[buffer(2)]], device float * owed [[buffer(3)]], TILE) {
    threadgroup float part[GROUPS*HALVES*MOST];
    const int first = at.y*HALVES*16;
    product_rows<HALVES, GROUPS>(down + ulong(at.x)*(INNER/256*PLACE), x + first*INNER, INNER, part, group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < HALVES*MOST; i += 32*GROUPS) { float v = 0; EVERY (ushort g = 0; g < GROUPS; ++g) v += part[g*HALVES*MOST + i]; owed[(first + i/32)*WIDTH + at.x*32 + i%32] = v; }
}
#define ROWS_OPEN(NAME, HALVES, UP) template [[host_name(NAME)]] kernel decltype(muse_unit_rows_open<HALVES, UP>) muse_unit_rows_open<HALVES, UP>;
ROWS_OPEN("muse_unit_rows_gate_16", 1, false) ROWS_OPEN("muse_unit_rows_gate_32", 2, false) ROWS_OPEN("muse_unit_rows_up_16", 1, true) ROWS_OPEN("muse_unit_rows_up_32", 2, true)
template [[host_name("muse_unit_rows_down_16")]] kernel decltype(muse_unit_rows_down<1>) muse_unit_rows_down<1>; template [[host_name("muse_unit_rows_down_32")]] kernel decltype(muse_unit_rows_down<2>) muse_unit_rows_down<2>;
