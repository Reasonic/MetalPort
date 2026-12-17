#include <metal_stdlib>
using namespace metal;

// One SIMD group reads a 64 x 32 score tile once for both directions.
kernel void tile_max(device float2* row, device float2* col, device const float* scores,
                     constant int& h, constant int& w, constant int& start,
                     uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint nx = (uint(w) + 31u) / 32u;
    uint tile = tid / 32u, x = (tile % nx) * 32u + lane, y = (tile / nx) * 64u;
    float best = -INFINITY;
    int index = 0;
    uint limit = min(y + 64u, uint(h));
    for (uint i = y; i < limit; ++i) {
        float v = x < uint(w) ? scores[ulong(i) * ulong(w) + x] : -INFINITY;
        if (v > best) {best = v; index = int(i);}
        float m = simd_max(v);
        int winner = simd_min(v == m ? int(x) : INT_MAX);
        if (lane == 0u) row[ulong(i) * ulong(nx) + tile % nx] = float2(m, as_type<float>(winner));
    }
    if (x < uint(w)) col[ulong(x) * ulong((uint(h) + 63u) / 64u) + y / 64u] = float2(best, as_type<float>(index + start));
}

kernel void merge_max(device int* ids, device float* maxima, device const float2* partial,
                      constant int& width, constant int& start, constant int& accumulate,
                      uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i = tid / 32u;
    float best = -INFINITY;
    int index = INT_MAX;
    ulong base = ulong(i) * ulong(width);
    for (uint j = lane; j < uint(width); j += 32u) {
        float2 pair = partial[base + j];
        if (pair.x > best) {best = pair.x; index = as_type<int>(pair.y);}
    }
    float m = simd_max(best);
    int winner = simd_min(best == m ? index : INT_MAX);
    ulong dst = ulong(i) + ulong(start);
    if (lane == 0u && (!accumulate || maxima[dst] < m)) {
        ids[dst] = winner;
        maxima[dst] = m;
    }
}
