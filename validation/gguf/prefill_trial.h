#pragma once
// Run and hash Metal operations in isolation on deterministic inputs.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct Trial {
    // Short runs count dispatches. Longer runs keep the GPU busy before
    // measuring small ops, which otherwise include clock ramp-up noise.
    inline static bool sustained = false;
    ggml_context * ctx = ggml_init({8 << 20, nullptr, true});
    ggml_backend_buffer_t buf = nullptr;
    std::mt19937 rng{375};
    ~Trial() {
        if (buf) ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    void fill(ggml_tensor * tensor, float scale, float offset = 0) {
        std::vector<float> x(ggml_nelements(tensor));
        for (auto & elem : x) elem = offset + scale*(int(rng()%8193)-4096)/4096;
        ggml_backend_tensor_set(tensor, x.data(), 0, ggml_nbytes(tensor));
    }

    bool run(ggml_backend_t gpu, ggml_tensor * out, const char * name,
             ggml_tensor * side = nullptr, ggml_tensor * state = nullptr, ggml_tensor * first = nullptr) {
        auto * graph = ggml_new_graph(ctx);
        if (first) ggml_build_forward_expand(graph, first);
        if (side) ggml_build_forward_expand(graph, side);
        ggml_build_forward_expand(graph, out);
        std::vector<float> initial(state ? ggml_nelements(state) : 0);
        if (state) ggml_backend_tensor_get(state, initial.data(), 0, ggml_nbytes(state));
        using clock = std::chrono::steady_clock;
        std::vector<double> times;
        const int warmup = sustained ? 16 : 2;
        const int samples = sustained ? 65 : 11;
        for (int i = 0; i < warmup + samples; ++i) {
            if (state) ggml_backend_tensor_set(state, initial.data(), 0, ggml_nbytes(state));
            const auto start = clock::now();
            if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return false;
            ggml_backend_synchronize(gpu);
            if (i >= warmup) times.push_back(std::chrono::duration<double, std::milli>(clock::now()-start).count());
        }
        std::sort(times.begin(), times.end());
        std::vector<float> result(ggml_nelements(out));
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        for (float val : result) if (!std::isfinite(val)) return false;
        unsigned char sha[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(result.data(), (CC_LONG)ggml_nbytes(out), sha);
        printf("%s %zu %.5f ", name, result.size(), times[times.size()/2]);
        for (auto byte : sha) printf("%02x", byte);
        printf("\n");
        fflush(stdout);
        return true;
    }
};

inline bool digest(ggml_tensor * tensor, const char * name, const char * suffix) {
    std::vector<float> data(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
    for (float f : data) if (!std::isfinite(f)) return false;
    unsigned char sha[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.data(), (CC_LONG)ggml_nbytes(tensor), sha);
    printf("%s_%s %zu ", name, suffix, data.size());
    for (auto byte : sha) printf("%02x", byte);
    printf("\n");
    return true;
}
