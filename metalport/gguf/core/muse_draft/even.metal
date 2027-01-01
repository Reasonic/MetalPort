// The feed-forward of Muse's draft with weights of 3 bits (q3.even) on an M5, 1 to 16 rows. Otherwise as muse/unit.metal. The target must not use it.
#include "q3_even.metalh"
constant int WIDTH = 6656, INNER = 19968;
#define PLACES uint tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
kernel void muse_draft_even_open(device const uchar * gate [[buffer(1)]], device const uchar * up [[buffer(2)]], device const half * x [[buffer(3)]], device const float * factor [[buffer(4)]], device half * values [[buffer(5)]], PLACES) {
    constexpr ushort GROUPS = 8; threadgroup float part[GROUPS*2*MOST];
    device const uchar * w[2] = {gate + ulong(tg)*(WIDTH/256*EIGHT), up + ulong(tg)*(WIDTH/256*EIGHT)};
    even_product<2, GROUPS, 2>(w, x, WIDTH, 0, WIDTH/32, part, group, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*GROUPS) {
        float2 v = 0;
        EVERY (ushort g = 0; g < GROUPS; ++g) v += float2(part[g*2*MOST + i], part[(g*2 + 1)*MOST + i]);
        v *= factor[i/32];
        values[i/32*INNER + tg*32 + i%32] = half(clamp(v.x/(1 + exp(-v.x))*v.y, -65504.0f, 65504.0f));
    }
}
kernel void muse_draft_even_down(device const uchar * weights [[buffer(1)]], device const half * x [[buffer(2)]], device float * owed [[buffer(3)]], PLACES) {
    constexpr ushort GROUPS = 8; threadgroup float part[GROUPS*MOST];
    device const uchar * w[1] = {weights + ulong(tg)*(INNER/256*EIGHT)};
    even_product<1, GROUPS, 2>(w, x, INNER, 0, INNER/32, part, group, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < rows*32; i += 32*GROUPS) { float v = 0; EVERY (ushort g = 0; g < GROUPS; ++g) v += part[g*MOST + i]; owed[i/32*WIDTH + tg*32 + i%32] = v; }
}
