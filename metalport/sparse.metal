#include <metal_stdlib>
using namespace metal;

#define GATHER(NAME, TYPE) \
kernel void NAME(device TYPE* patches, device const TYPE* features, \
                 device const int* rows, constant int& offset, \
                 constant int& width, constant int& count, \
                 uint tid [[thread_position_in_grid]]) { \
    int src = rows[offset + int(tid)/width]; \
    patches[tid] = (src >= 0 && src < count) ? features[src*width + int(tid)%width] : TYPE(0); \
}
GATHER(gather1, T)
GATHER(gather4, V)

kernel void insert_rows(device int* table, device const int* locations,
                        uint tid [[thread_position_in_grid]]) {
    table[locations[tid]] = int(tid);
}

kernel void find_rows(device int* rows, device const int* table,
                      device const int* base, device const int* delta,
                      constant int& k, uint tid [[thread_position_in_grid]]) {
    rows[tid] = table[base[tid/k] + delta[tid%k]];
}

// Unique source and target coordinates imply a unique write per (source, offset).
kernel void reverse_rows(device int* inverse, device const int* rows,
                         constant int& count, constant int& k,
                         uint tid [[thread_position_in_grid]]) {
    int i = rows[tid];
    if (i >= 0 && i < count) inverse[i*k + tid%k] = int(tid/k);
}
