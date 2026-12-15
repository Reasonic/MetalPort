#include <metal_stdlib>
using namespace metal;

// One SIMD group reads a 64 x 32 score tile once for both directions.
kernel void tile_max(device float2* row, device float2* col, device const float* scores,
                     constant int& h, constant int& w, constant int& start,
                     uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int nx = (w+31)/32;
    int tile = int(tid)/32, x = tile%nx*32+int(lane), y = tile/nx*64;
    float best = -INFINITY;
    int index = 0;
    for (int i=y; i<min(y+64,h); ++i) {
        float v = x<w ? scores[i*w+x] : -INFINITY;
        if (v > best) {best=v; index=i;}
        float m = simd_max(v);
        int winner = simd_min(v==m ? x : INT_MAX);
        if (lane==0) row[i*nx+tile%nx] = float2(m,as_type<float>(winner));
    }
    if (x<w) col[x*((h+63)/64)+y/64] = float2(best,as_type<float>(index+start));
}

kernel void merge_max(device int* ids, device float* maxima, device const float2* partial,
                      constant int& width, constant int& start, constant int& accumulate,
                      uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    int i = int(tid)/32;
    float best = -INFINITY;
    int index = INT_MAX;
    for (int j=int(lane); j<width; j+=32) {
        float2 pair = partial[i*width+j];
        if (pair.x>best) {best=pair.x; index=as_type<int>(pair.y);}
    }
    float m = simd_max(best);
    int winner = simd_min(best==m ? index : INT_MAX);
    if (lane==0 && (!accumulate || maxima[i+start]<m)) {
        ids[i+start]=winner;
        maxima[i+start]=m;
    }
}
