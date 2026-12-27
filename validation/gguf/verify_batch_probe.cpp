// Independent weights and inputs in one command graph. Synchronize once per
// graph and hash every result, so short projections aren't dominated by IPC.
#include "prefill_trial.h"
#include <cstdlib>
#include <dlfcn.h>

static bool measure(ggml_backend_t gpu, const char * label, ggml_type type,
                    int k, int m, int columns, int count, bool paired=false) {
    Trial t;
    auto * graph = ggml_new_graph(t.ctx);
    std::vector<ggml_tensor *> weights, inputs, outputs;
    for (int i = 0; i < count; ++i) {
        auto * w = ggml_new_tensor_2d(t.ctx, type, k, m);
        auto * x = paired && i%2 ? inputs.back() : ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, k, columns);
        auto * y = ggml_mul_mat(t.ctx, w, x);
        if (i == count-1) ggml_set_name(y, "result_output");
        ggml_set_output(y);
        ggml_build_forward_expand(graph, y);
        weights.push_back(w);
        inputs.push_back(x);
        outputs.push_back(y);
    }
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    std::vector<float> values(64*k);
    std::vector<unsigned char> rows(64*ggml_row_size(type,k));
    for (int i = 0; i < count; ++i) {
        for (float & v : values) v = (int(t.rng()%8193)-4096)/4096.f;
        if (ggml_quantize_chunk(type, values.data(), rows.data(), 0, 64, k, nullptr) != rows.size()) return false;
        for (size_t pos = 0; pos < ggml_nbytes(weights[i]); pos += rows.size()) {
            ggml_backend_tensor_set(weights[i], rows.data(), pos, std::min(rows.size(), ggml_nbytes(weights[i])-pos));
        }
        if (!paired || i%2==0) t.fill(inputs[i], 1);
    }
    if (type==GGML_TYPE_Q5_K && getenv("MP_SYNTHETIC_Q5")) {
        ggml_backend_buffer_set_usage(t.buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (setenv("MP_LIVE_PLANES","1",1) || setenv("MP_TRACE_VERIFY","1",1)) return false;
    }
    if (paired) {
        using pack_fn=size_t (*)(const ggml_tensor *,size_t);
        const auto pack=reinterpret_cast<pack_fn>(dlsym(RTLD_DEFAULT,"mp_prepare_q8"));
        if (pack) {
            ggml_backend_buffer_set_usage(t.buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (auto * w:weights) if (pack(w,ggml_nbytes(w))!=ggml_nbytes(w)) return false;
        }
        if (setenv("MP_TRACE_VERIFY","1",1)) return false;
    }
    using clock = std::chrono::steady_clock;
    std::vector<double> times;
    for (int i = -8; i < 41; ++i) {
        auto start = clock::now();
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_synchronize(gpu);
        if ((paired || getenv("MP_SYNTHETIC_Q5")) && i==-8 && unsetenv("MP_TRACE_VERIFY")) return false;
        if (i >= 0) times.push_back(std::chrono::duration<double, std::milli>(clock::now()-start).count());
    }
    std::sort(times.begin(), times.end());
    std::vector<float> result(size_t(m)*columns*count);
    for (int i = 0; i < count; ++i)
        ggml_backend_tensor_get(outputs[i], result.data()+size_t(i)*m*columns, 0, ggml_nbytes(outputs[i]));
    for (float f : result) if (!std::isfinite(f)) return false;
    unsigned char sha[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(result.data(), (CC_LONG)(result.size()*sizeof(float)), sha);
    printf("%s %zu %.5f ", label, result.size(), times[20]);
    for (auto b : sha) printf("%02x", b);
    printf("\n");
    return true;
}

int main(int argc, char ** argv) {
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    if (argc == 2 && !strcmp(argv[1], "shared8")) {
        const bool ok = measure(gpu,"narrow",GGML_TYPE_Q8_0,2048,512,4,64,true)
                     && measure(gpu,"full",GGML_TYPE_Q8_0,1024,3584,4,24,true)
                     && measure(gpu,"short",GGML_TYPE_Q8_0,960,320,4,128,true)
                     && measure(gpu,"eight",GGML_TYPE_Q8_0,1536,768,8,64,true)
                     && measure(gpu,"deep",GGML_TYPE_Q8_0,4096,512,4,32,true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "q5-transfer")) {
        // Amortize submission overhead on the two independent test widths.
        const bool ok = measure(gpu,"four",GGML_TYPE_Q5_K,1536,11008,4,8)
                     && measure(gpu,"eight",GGML_TYPE_Q5_K,1280,5632,8,16)
                     && measure(gpu,"eight_aligned",GGML_TYPE_Q5_K,2048,5632,8,12)
                     && measure(gpu,"four_odd",GGML_TYPE_Q5_K,1280,5632,4,16);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "q5")) {
        const bool ok = measure(gpu,"large",GGML_TYPE_Q5_K,2048,12288,4,8)
                     && measure(gpu,"deep",GGML_TYPE_Q5_K,4096,8192,4,6)
                     && measure(gpu,"shallow",GGML_TYPE_Q5_K,1024,4096,4,16)
                     && measure(gpu,"odd_k",GGML_TYPE_Q5_K,1280,2048,4,16)
                     && measure(gpu,"eight",GGML_TYPE_Q5_K,2048,4096,8,8)
                     && measure(gpu,"tail",GGML_TYPE_Q5_K,1024,1031,4,8)
                     && measure(gpu,"three",GGML_TYPE_Q5_K,1536,4096,3,8);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "q8")) {
        bool ok = measure(gpu, "small", GGML_TYPE_Q8_0, 960, 960, 4, 48)
               && measure(gpu, "gate", GGML_TYPE_Q8_0, 2048, 512, 4, 40)
               && measure(gpu, "up", GGML_TYPE_Q8_0, 2048, 8192, 4, 8)
               && measure(gpu, "down", GGML_TYPE_Q8_0, 4096, 2048, 4, 12)
               && measure(gpu, "narrow", GGML_TYPE_Q8_0, 8192, 260, 4, 24)
               && measure(gpu, "wide", GGML_TYPE_Q8_0, 1024, 4096, 8, 16)
               && measure(gpu, "pair", GGML_TYPE_Q8_0, 1536, 256, 2, 32)
               && measure(gpu, "odd", GGML_TYPE_Q8_0, 1024, 257, 4, 16)
               && measure(gpu, "tail", GGML_TYPE_Q8_0, 1024, 1030, 4, 16);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "depths")) {
        bool ok = true;
        for (int k : {256,512,768,1024,1536,2048,4096,8192}) {
            char label[32];
            snprintf(label, sizeof(label), "q6_k%d", k);
            ok = ok && measure(gpu, label, GGML_TYPE_Q6_K, k, 4096, 4, std::max(4, 16384/k));
        }
        ok = ok && measure(gpu,"q6_down",GGML_TYPE_Q6_K,8960,1536,4,8)
                && measure(gpu,"q6_narrow",GGML_TYPE_Q6_K,1536,256,4,32);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    bool ok = measure(gpu, "q6four", GGML_TYPE_Q6_K, 256, 8192, 4, 32)
           && measure(gpu, "q6wide", GGML_TYPE_Q6_K, 256, 16384, 8, 16)
           && measure(gpu, "q6small", GGML_TYPE_Q6_K, 256, 2048, 4, 64)
           && measure(gpu, "q5four", GGML_TYPE_Q5_K, 2048, 12288, 4, 8)
           && measure(gpu, "q5deep", GGML_TYPE_Q5_K, 4096, 8192, 4, 6);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
