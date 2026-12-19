#pragma once
#include "prefill_trial.h"

enum class Routing { uniform, skew, boundary, single, skipped };

inline void fill_expert(Trial & t, ggml_tensor * a) {
    const bool q4 = a->type == GGML_TYPE_Q4_K;
    // Random packed codes and six-bit scales. Use finite, nontrivial block multipliers.
    std::vector<unsigned char> bytes(ggml_nbytes(a));
    for (size_t i=0; i<ggml_nbytes(a); i+=ggml_type_size(a->type)) {
        for (size_t j=0; j<ggml_type_size(a->type); j+=4) {
            uint32_t bits = t.rng();
            memcpy(bytes.data()+i+j,&bits, 4);
        }
        auto scale = ggml_fp32_to_fp16((1+t.rng()%101)*0.000003f);
        memcpy(bytes.data()+i,&scale, sizeof(scale));
        if (q4) memcpy(bytes.data()+i+2,&scale,sizeof(scale));
    }
    ggml_backend_tensor_set(a, bytes.data(), 0, bytes.size());
}

inline bool fill_routes(Trial & t, ggml_tensor * storage, int top, int count, Routing routing) {
    const int stride = storage->ne[0];
    const int n = storage->ne[1];
    std::vector<int32_t> rows(ggml_nelements(storage), -1);
    for (int i = 0; i < n*top; ++i) {
        int id = t.rng()%count;
        if (routing == Routing::skew && t.rng()%4) id %= count/8;
        if (routing == Routing::single) id = 0;
        if (routing == Routing::skipped) id = -1;
        rows[(i/top)*stride + i%top] = id;
    }
    if (routing == Routing::boundary) {
        // Exact counts around each product boundary, repeated slots and holes.
        int row = 0, expert = 0;
        std::fill(rows.begin(), rows.end(), -1);
        for (int size : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 128, 129}) {
            if (row + size > n*top || expert >= count) return false;
            for (int j = 0; j < size; ++j, ++row) rows[(row/top)*stride + row%top] = expert;
            ++expert;
        }
    }
    ggml_backend_tensor_set(storage, rows.data(), 0, ggml_nbytes(storage));
    return true;
}
