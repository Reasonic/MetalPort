// Muse's feed-forward and its output table for 1 to 16 rows on chips with a matrix unit (M5). Weights in the order q4.rows32, inputs in FP16.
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
