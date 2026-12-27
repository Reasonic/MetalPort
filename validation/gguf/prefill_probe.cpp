// Measure Metal prefill operations in isolation on the same deterministic inputs.
#include "expert_inputs.h"
#include <cstdlib>

static bool recurrent(ggml_backend_t gpu, const char * name, int n, int heads,
                      int dim, int batches, int gates = 1, bool transpose = false,
                      int history = 0, bool keep = false, int accepted = 0) {
    Trial t;
    auto input = [&](int h) {
        return ggml_new_tensor_4d(t.ctx, GGML_TYPE_F32, dim,
                                  transpose ? n : h, transpose ? h : n, batches);
    };
    auto view = [&](ggml_tensor * x) {
        return transpose ? ggml_permute(t.ctx, x, 0, 2, 1, 3) : x;
    };
    auto * q = input(heads/2);
    auto * k = ggml_dup_tensor(t.ctx, q);
    auto * v = input(heads);
    auto * gate = ggml_new_tensor_4d(t.ctx, GGML_TYPE_F32, gates, heads, n, batches);
    auto * beta = ggml_new_tensor_4d(t.ctx, GGML_TYPE_F32, 1, heads, n, batches);
    auto * state = ggml_new_tensor_4d(t.ctx, GGML_TYPE_F32, dim, dim, heads, batches);
    auto mem = [&](int width, int h, int n_steps) {
        return history ? ggml_new_tensor_4d(t.ctx, GGML_TYPE_F32, width, h, n_steps, batches) : nullptr;
    };
    auto * pk = mem(dim, heads/2, history);
    auto * pv = mem(dim, heads, history);
    auto * pg = mem(gates, heads, 2*history);
    auto * count = history ? ggml_new_tensor_1d(t.ctx, GGML_TYPE_I32, batches) : nullptr;
    auto * out = ggml_gated_delta_net_ext(t.ctx, view(q), view(k), view(v), gate, beta, state,
                                         pk, pv, pg, count, keep);
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    t.fill(q, 0.2f);
    t.fill(k, 0.125f);
    t.fill(v, 1);
    t.fill(gate, 0.2f,-0.21f);
    t.fill(beta, 0.4f, 0.5f);
    t.fill(state, 0.5f);
    if (history) {
        t.fill(pk, 0.125f);
        t.fill(pv, 1);
        t.fill(pg, 0.2f, -0.21f);
        std::vector<int32_t> counts(batches);
        for (int i=0; i<batches; ++i) counts[i]=(accepted + i) % (history + 1);
        ggml_backend_tensor_set(count, counts.data(), 0, batches*sizeof(int32_t));
    }
    return t.run(gpu, out, name);
}

static bool experts(ggml_backend_t gpu, const char * name, int n, int k, int m,
                    int count, int top, bool broadcast, Routing routing = Routing::uniform,
                    bool q4 = false, bool padded = false) {
    Trial t;
    auto * a = ggml_new_tensor_3d(t.ctx, q4 ? GGML_TYPE_Q4_K : GGML_TYPE_IQ4_XS, k, m, count);
    auto * x = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, k, broadcast ? 1 : top, n);
    const int stride = top + (padded ? 4 : 0);
    auto * storage = ggml_new_tensor_2d(t.ctx, GGML_TYPE_I32, stride, n);
    auto * ids = padded ? ggml_view_2d(t.ctx, storage, top, n, storage->nb[1], 0) : storage;
    auto * out = ggml_mul_mat_id(t.ctx, a, x, ids);
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    fill_expert(t, a);
    t.fill(x, 1);
    if (!fill_routes(t, storage, top, count, routing)) return false;
    return t.run(gpu, out, name);
}

static bool dense(ggml_backend_t gpu, const char * name, ggml_type type,
                  int k, int m, int n, bool unique = false, bool target = false) {
    Trial t;
    auto * a = ggml_new_tensor_2d(t.ctx, type, k, m);
    auto * x = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, k, n);
    auto * out = ggml_mul_mat(t.ctx, a, x);
    if (target) {
        ggml_set_name(out, "result_output");
        ggml_set_output(out);
    }
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    if (type==GGML_TYPE_Q5_K && getenv("MP_SYNTHETIC_Q5")) {
        ggml_backend_buffer_set_usage(t.buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (setenv("MP_LIVE_PLANES","1",1)) return false;
    }
    const int chunk = unique ? m : 32;
    std::vector<float> values(chunk*k);
    for (float & v : values) v = (int(t.rng()%8193)-4096)/4096.f;
    std::vector<unsigned char> rows(chunk*ggml_row_size(type, k));
    if (ggml_quantize_chunk(type, values.data(), rows.data(), 0, chunk, k, nullptr)!=rows.size()) return false;
    for (size_t pos=0; pos<ggml_nbytes(a); pos+=rows.size()) {
        ggml_backend_tensor_set(a, rows.data(), pos, std::min(rows.size(), ggml_nbytes(a)-pos));
    }
    t.fill(x, 1);
    return t.run(gpu, out, name);
}

static bool batched_dense(ggml_backend_t gpu) {
    Trial t;
    // Shared weights and two batches with padding between token rows.
    constexpr int k = 1024, m = 517, n = 519;
    auto * w = ggml_new_tensor_2d(t.ctx, GGML_TYPE_Q8_0, k, m);
    auto * storage = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, k + 16, n, 2);
    auto * x = ggml_view_3d(t.ctx, storage, k, n, 2, storage->nb[1], storage->nb[2], 0);
    auto * out = ggml_mul_mat(t.ctx, w, x);
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    std::vector<float> values(k*m);
    for (float & v : values) v = (int(t.rng()%8193)-4096)/4096.f;
    std::vector<unsigned char> rows(ggml_nbytes(w));
    if (ggml_quantize_chunk(w->type, values.data(), rows.data(), 0, m, k, nullptr) != rows.size()) return false;
    ggml_backend_tensor_set(w, rows.data(), 0, rows.size());
    t.fill(storage, 1);
    return t.run(gpu, out, "q8_batched");
}

int main(int argc, char ** argv) {
    if (argc == 2 && !strcmp(argv[1], "locality")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        Trial::sustained = true;
        const bool ok = dense(gpu, "q5four", GGML_TYPE_Q5_K, 2048, 12288, 4, true, true)
                     && dense(gpu, "q5deep", GGML_TYPE_Q5_K, 4096, 8192, 4, true, true)
                     && dense(gpu, "q5wide", GGML_TYPE_Q5_K, 1024, 16384, 4, true, true)
                     && dense(gpu, "q6four", GGML_TYPE_Q6_K, 256, 8192, 4, true, true)
                     && dense(gpu, "q6wide", GGML_TYPE_Q6_K, 256, 16384, 8, true, true)
                     && dense(gpu, "q6small", GGML_TYPE_Q6_K, 256, 2048, 4, true, true)
                     && dense(gpu, "q6tail", GGML_TYPE_Q6_K, 256, 8194, 4, true, true)
                     && dense(gpu, "q5tail", GGML_TYPE_Q5_K, 1024, 8194, 4, true, true)
                     && dense(gpu, "q5short", GGML_TYPE_Q5_K, 1024, 8192, 3, true, true)
                     && dense(gpu, "q6one", GGML_TYPE_Q6_K, 256, 8192, 1, true, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "teams")) {
        setenv("MP_TRACE_VERIFY", "1", 1);
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        Trial::sustained = true;
        const bool ok = dense(gpu, "q5four", GGML_TYPE_Q5_K, 2048, 12288, 4, true, true)
                     && dense(gpu, "q6four", GGML_TYPE_Q6_K, 2048, 248320, 4, false, true)
                     && dense(gpu, "q6small", GGML_TYPE_Q6_K, 1024, 8192, 4, true, true)
                     && dense(gpu, "q6hidden", GGML_TYPE_Q6_K, 1024, 8192, 4, true)
                     && dense(gpu, "q5tail", GGML_TYPE_Q5_K, 1024, 8194, 4, true, true)
                     && dense(gpu, "q6tail", GGML_TYPE_Q6_K, 1024, 8194, 4, true, true)
                     && dense(gpu, "q5short", GGML_TYPE_Q5_K, 2048, 12288, 3, true, true)
                     && dense(gpu, "q6wide", GGML_TYPE_Q6_K, 1024, 8192, 8, true, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "panels")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu || setenv("MP_TRACE_VERIFY", "1", 1)) return 1;
        Trial::sustained = true;
        const bool ok = dense(gpu, "hold1", GGML_TYPE_Q8_0, 3584, 256, 3072, true)
                     && dense(gpu, "hold2", GGML_TYPE_Q8_0, 7168, 448, 2048, true)
                     && dense(gpu, "hold3", GGML_TYPE_Q8_0, 5120, 324, 4096, true)
                     && dense(gpu, "hold4", GGML_TYPE_Q8_0, 4096, 192, 8192, true)
                     && dense(gpu, "hold5", GGML_TYPE_Q8_0, 6144, 256, 2560, true)
                     && dense(gpu, "hold6", GGML_TYPE_Q8_0, 10240, 384, 2048, true)
                     && dense(gpu, "target", GGML_TYPE_Q8_0, 8192, 260, 2048, true)
                     && dense(gpu, "long", GGML_TYPE_Q8_0, 6144, 384, 4096, true)
                     && dense(gpu, "partial", GGML_TYPE_Q8_0, 8192, 260, 2044, true)
                     && dense(gpu, "wide", GGML_TYPE_Q8_0, 4096, 512, 2048, true)
                     && dense(gpu, "below", GGML_TYPE_Q8_0, 2048, 256, 2048, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "slender")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu || setenv("MP_TRACE_VERIFY", "1", 1)) return 1;
        const bool ok = dense(gpu, "m128", GGML_TYPE_Q8_0, 4096, 128, 2048, true)
                     && dense(gpu, "m192", GGML_TYPE_Q8_0, 5120, 192, 4096, true)
                     && dense(gpu, "m256", GGML_TYPE_Q8_0, 8192, 256, 2048, true)
                     && dense(gpu, "m260", GGML_TYPE_Q8_0, 8192, 260, 2048, true)
                     && dense(gpu, "m320", GGML_TYPE_Q8_0, 6144, 320, 3072, true)
                     && dense(gpu, "m384", GGML_TYPE_Q8_0, 3072, 384, 4096, true)
                     && dense(gpu, "m512", GGML_TYPE_Q8_0, 4096, 512, 4096, true)
                     && dense(gpu, "m640", GGML_TYPE_Q8_0, 4096, 640, 2048, true)
                     && dense(gpu, "odd", GGML_TYPE_Q8_0, 4608, 300, 2051, true)
                     && dense(gpu, "tail", GGML_TYPE_Q8_0, 8192, 260, 2044, true)
                     && dense(gpu, "short", GGML_TYPE_Q8_0, 8192, 260, 1024, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "stream8")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu || setenv("MP_TRACE_VERIFY", "1", 1)) return 1;
        const bool ok = dense(gpu, "down", GGML_TYPE_Q8_0, 4096, 2048, 2048, true)
                     && dense(gpu, "narrow", GGML_TYPE_Q8_0, 8192, 260, 2048, true)
                     && dense(gpu, "up", GGML_TYPE_Q8_0, 2048, 8192, 2048, true)
                     && dense(gpu, "gate", GGML_TYPE_Q8_0, 2048, 512, 2048, true)
                     && dense(gpu, "tail", GGML_TYPE_Q8_0, 1536, 388, 1031, true)
                     && dense(gpu, "long", GGML_TYPE_Q8_0, 6144, 384, 4096, true)
                     && dense(gpu, "small", GGML_TYPE_Q8_0, 512, 2048, 2048, true)
                     && dense(gpu, "skip", GGML_TYPE_Q8_0, 1056, 512, 512, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "stage")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu || setenv("MP_TRACE_VERIFY", "1", 1)) return 1;
        const bool ok = dense(gpu, "large", GGML_TYPE_Q5_K, 2048, 12288, 2048, true)
                     && dense(gpu, "down", GGML_TYPE_Q8_0, 4096, 2048, 2048, true)
                     && dense(gpu, "narrow", GGML_TYPE_Q8_0, 8192, 260, 2048, true)
                     && dense(gpu, "up", GGML_TYPE_Q8_0, 2048, 8192, 2048, true)
                     && dense(gpu, "medium", GGML_TYPE_Q5_K, 1280, 5632, 1024, true)
                     && dense(gpu, "tail", GGML_TYPE_Q5_K, 1024, 1032, 519, true)
                     && dense(gpu, "short", GGML_TYPE_Q5_K, 1024, 2048, 256, true)
                     && dense(gpu, "unaligned", GGML_TYPE_Q8_0, 1056, 4096, 512, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "q5-transfer")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu || setenv("MP_TRACE_VERIFY","1",1)) return 1;
        // Independent widths and unique weight rows, including two half-tile
        // tails, a one-token tail, a smaller grid and multi-output graphs.
        const bool ok = dense(gpu, "expand", GGML_TYPE_Q5_K, 1536, 11008, 1024, true)
                     && dense(gpu, "mid", GGML_TYPE_Q5_K, 1280, 5632, 2048, true)
                     && dense(gpu, "both_edges", GGML_TYPE_Q5_K, 1024, 8256, 1088, true)
                     && dense(gpu, "one_tail", GGML_TYPE_Q5_K, 1024, 8704, 1025, true)
                     && dense(gpu, "below", GGML_TYPE_Q5_K, 1024, 4096, 1536, true)
                     && dense(gpu, "long", GGML_TYPE_Q5_K, 2048, 1536, 6144, true)
                     && dense(gpu, "four", GGML_TYPE_Q5_K, 1536, 11008, 4, true, true)
                     && dense(gpu, "eight", GGML_TYPE_Q5_K, 1280, 5632, 8, true, true)
                     && dense(gpu, "unaligned", GGML_TYPE_Q5_K, 1024, 2051, 4, true, true)
                     && dense(gpu, "tail", GGML_TYPE_Q5_K, 2048, 1536, 4, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "q5-edges")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        if (setenv("MP_TRACE_VERIFY","1",1)) return 1;
        const bool ok = dense(gpu, "full", GGML_TYPE_Q5_K, 2048, 12288, 2048, true)
                     && dense(gpu, "partial", GGML_TYPE_Q5_K, 2048, 12288, 2044, true)
                     && dense(gpu, "medium", GGML_TYPE_Q5_K, 2048, 4096, 1024, true)
                     && dense(gpu,"ragged",GGML_TYPE_Q5_K,1280,777,513,true)
                     && dense(gpu,"minimum",GGML_TYPE_Q5_K,1024,512,512,true)
                     && dense(gpu,"short",GGML_TYPE_Q5_K,1024,512,511,true)
                     && dense(gpu,"small_k",GGML_TYPE_Q5_K,768,1024,768,true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "q5-prompt")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        Trial::sustained = true;
        const bool ok = dense(gpu, "full", GGML_TYPE_Q5_K, 2048, 12288, 2048, true)
                     && dense(gpu, "partial", GGML_TYPE_Q5_K, 2048, 12288, 2044, true)
                     && dense(gpu, "medium", GGML_TYPE_Q5_K, 2048, 4096, 1024, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "k-locality")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        Trial::sustained = true;
        bool ok = true;
        for (int n : {1, 2, 3, 4, 6, 8}) {
            // Unique rows catch a wrong grid permutation. The very large
            // vocabulary case repeats packed rows to bound host setup.
            char name[48];
            auto project = [&](const char * label, ggml_type type, int k, int m, bool unique=true) {
                snprintf(name, sizeof(name), "%s_%d", label, n);
                return dense(gpu, name, type, k, m, n, unique);
            };
            ok = project("q5", GGML_TYPE_Q5_K, 2048, 12288) &&
                 project("q6", GGML_TYPE_Q6_K, 1024, 8192) &&
                 project("q5_tail", GGML_TYPE_Q5_K, 768, 514) &&
                 project("q6_tail", GGML_TYPE_Q6_K, 512, 516);
            if (ok && (n == 4 || n == 8)) {
                ok = project("vocab", GGML_TYPE_Q6_K, 2048, 248320, false);
            }
            if (!ok) break;
        }
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "decode-rows")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        Trial::sustained = true;
        bool ok = dense(gpu, "q5_large", GGML_TYPE_Q5_K, 2048, 12288, 1, true)
               && dense(gpu, "q5_mid", GGML_TYPE_Q5_K, 2048, 4096, 1, true)
               && dense(gpu, "q5_tail", GGML_TYPE_Q5_K, 1024, 514, 1, true)
               && dense(gpu, "q6_vocab", GGML_TYPE_Q6_K, 2048, 65536, 1, true)
               && dense(gpu, "q6_short", GGML_TYPE_Q6_K, 256, 8192, 1, true)
               && dense(gpu, "q6_tail", GGML_TYPE_Q6_K, 512, 516, 1, true)
               && dense(gpu, "q8_large", GGML_TYPE_Q8_0, 4096, 2048, 1, true)
               && dense(gpu, "q8_wide", GGML_TYPE_Q8_0, 2048, 8192, 1, true)
               && dense(gpu, "q8_narrow", GGML_TYPE_Q8_0, 8192, 260, 1, true)
               && dense(gpu, "q8_small", GGML_TYPE_Q8_0, 2048, 512, 1, true)
               && dense(gpu, "q8_tail", GGML_TYPE_Q8_0, 1024, 518, 1, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    const bool shared = argc == 2 && !strcmp(argv[1], "shared-mv");
    if (shared || (argc == 2 && !strcmp(argv[1], "short-blocks"))) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        bool ok = true;
        for (int width : {1, 2, 3, 4, 5, 6, 7, 8, 2048}) {
            if (shared && width > 8) continue;
            // Each output row has distinct quantized weights. Include partial
            // threadgroups and both neighbors of the specialized widths.
            char name[32];
            auto test = [&](const char * label, ggml_type type, int k, int m) {
                snprintf(name, sizeof(name), "%s_%d", label, width);
                return dense(gpu, name, type, k, m, width, true);
            };
            if (shared) {
                ok = test("q5", GGML_TYPE_Q5_K, 2048, 12288) &&
                     test("q6", GGML_TYPE_Q6_K, 2048, 32768) &&
                     test("q8", GGML_TYPE_Q8_0, 4096, 2048) &&
                     test("q8_mid", GGML_TYPE_Q8_0, 2048, 512) &&
                     test("q8_tail", GGML_TYPE_Q8_0, 8192, 260);
                if (!ok) break;
                continue;
            }
            if (!(test("q5", GGML_TYPE_Q5_K, 2048, 12288) &&
                  test("q8", GGML_TYPE_Q8_0, 4096, 2048) &&
                  test("q5_tail", GGML_TYPE_Q5_K, 768, 513) &&
                  test("q8_tail", GGML_TYPE_Q8_0, 1152, 779))) {
                ok = false;
                break;
            }
        }
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && (!strcmp(argv[1], "tiles") || !strcmp(argv[1], "tiles-quick"))) {
        if (unsetenv("GGML_METAL_FUSION_DEBUG")) return 1;
        Trial::sustained = !strcmp(argv[1], "tiles");
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        bool ok = dense(gpu, "q5_large", GGML_TYPE_Q5_K, 2048, 12288, 2048, true)
               && dense(gpu, "q5_mid", GGML_TYPE_Q5_K, 2048, 4096, 1024, true)
               && dense(gpu, "q5_tail", GGML_TYPE_Q5_K, 1024, 513, 2044, true)
               && dense(gpu, "q5_odd", GGML_TYPE_Q5_K, 1536, 769, 513, true)
               && dense(gpu, "q5_small", GGML_TYPE_Q5_K, 768, 512, 512, true)
               && dense(gpu, "q8_large", GGML_TYPE_Q8_0, 4096, 2048, 2048, true)
               && dense(gpu, "q8_wide", GGML_TYPE_Q8_0, 2048, 8192, 2048, true)
               && dense(gpu, "q8_mid", GGML_TYPE_Q8_0, 2048, 512, 2048, true)
               && dense(gpu, "q8_narrow", GGML_TYPE_Q8_0, 8192, 260, 2048, true)
               && dense(gpu, "q8_tail", GGML_TYPE_Q8_0, 1056, 511, 512, true)
               && dense(gpu, "q8_short", GGML_TYPE_Q8_0, 1024, 512, 511, true)
               && dense(gpu, "q8_odd", GGML_TYPE_Q8_0, 1056, 777, 513, true)
               && dense(gpu, "q8_small", GGML_TYPE_Q8_0, 992, 512, 512, true)
               && batched_dense(gpu);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 2 && (!strcmp(argv[1], "matrix") || !strcmp(argv[1], "matrix-quick"))) {
        if (unsetenv("GGML_METAL_FUSION_DEBUG")) return 1;
        Trial::sustained = !strcmp(argv[1], "matrix");
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        // Use distinct weight rows to detect any wrong output-tile offset.
        bool ok = dense(gpu, "q5_wide", GGML_TYPE_Q5_K, 2048, 12288, 2048, true)
               && dense(gpu, "q5_odd", GGML_TYPE_Q5_K, 1536, 769, 513, true)
               && dense(gpu, "q5_min", GGML_TYPE_Q5_K, 512, 128, 256, true)
               && dense(gpu, "q5_short", GGML_TYPE_Q5_K, 512, 128, 255, true)
               && dense(gpu, "q5_narrow", GGML_TYPE_Q5_K, 512, 127, 256, true)
               && dense(gpu, "q5_small_k", GGML_TYPE_Q5_K, 256, 128, 256, true)
               && experts(gpu, "q4_skew", 2048, 512, 2048, 256, 8, false, Routing::skew, true)
               && experts(gpu, "q4_uniform", 2048, 512, 2048, 256, 8, false, Routing::uniform, true)
               && experts(gpu, "q4_ragged", 511, 768, 257, 32, 4, true, Routing::boundary, true, true)
               && experts(gpu, "iq4_control", 2048, 2048, 512, 256, 8, true, Routing::skew);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc==2 && !strcmp(argv[1], "replay")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        const bool ok = recurrent(gpu, "fresh", 2048, 32, 128, 1, 1, false, 4)
            && recurrent(gpu, "chunk", 1024, 32, 128, 1, 1, false, 8, false, 7)
            && recurrent(gpu, "mixed", 257, 8, 128, 4, 1, true, 3, false, 3)
            && recurrent(gpu, "verify", 4, 32, 128, 1, 1, false, 4, true, 2)
            && recurrent(gpu, "single", 1, 16, 128, 3, 1, false, 3, true, 3)
            && recurrent(gpu, "full", 8, 16, 128, 1, 1, false, 8, false, 8)
            && recurrent(gpu, "keep", 31, 4, 128, 2, 1, true, 1, true, 0)
            && recurrent(gpu, "kda", 256, 4, 128, 2, 128, false, 4, true, 1)
            && recurrent(gpu, "small", 8, 8, 64, 2, 1, false, 2, false, 2);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc==2 && !strcmp(argv[1], "delta_schedule")) {
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        const bool ok = recurrent(gpu, "long", 2048, 32, 128, 1)
            && recurrent(gpu, "short", 512, 32, 128, 1)
            && recurrent(gpu, "boundary", 32, 4, 128, 1)
            && recurrent(gpu, "odd_strided", 129, 16, 128, 2, 1, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    const bool projection = argc == 2 && !strcmp(argv[1], "projection");
    const bool extended = projection || (argc == 2 && !strcmp(argv[1], "extended"));
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "delta") &&
                     strcmp(argv[1], "moe") && strcmp(argv[1], "dense") && !extended)) return 2;
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    bool ok=true;
    if (argc==1 || extended || !strcmp(argv[1], "delta")) {
        ok = recurrent(gpu, "delta", 1024, 32, 128, 1)
          && recurrent(gpu, "below", 31, 8, 128, 1)
          && recurrent(gpu, "strided", 32, 8, 128, 2, 1, true)
          && recurrent(gpu, "odd", 257, 16, 128, 2)
          && recurrent(gpu, "small", 129, 8, 64, 1)
          && recurrent(gpu, "channel", 65, 8, 128, 1, 128)
          && recurrent(gpu, "decode", 1, 8, 128, 1);
    }
    if (ok && (argc==1 || extended || !strcmp(argv[1], "moe"))) {
        ok = experts(gpu, "gate_up", 1024, 2048, 1024, 256, 8, true)
          && experts(gpu, "down", 1024, 512, 2048, 256, 8, false)
          && experts(gpu, "tail", 217, 768, 132, 32, 4, true);
    }
    if (ok && extended) {
        ok = experts(gpu, "wide", 1024, 2048, 1024, 256, 8, true, Routing::skew)
          && experts(gpu, "narrow", 1024, 2048, 512, 256, 8, true, Routing::skew)
          && experts(gpu, "q4", 1024, 512, 2048, 256, 8, false, Routing::skew, true)
          && experts(gpu, "balanced", 1024, 512, 2048, 256, 8, false, Routing::uniform, true)
          && experts(gpu, "single", 257, 256, 133, 32, 4, false, Routing::single)
          && experts(gpu, "hot", 1024, 512, 1024, 128, 1, true, Routing::single, true)
          && experts(gpu, "padded", 256, 768, 129, 32, 4, true, Routing::boundary, false, true)
          && experts(gpu, "padded_q4", 257, 512, 67, 32, 4, false, Routing::boundary, true, true)
          && experts(gpu, "skipped", 256, 512, 128, 32, 4, false, Routing::skipped, true)
          && experts(gpu, "fallback", 255, 512, 129, 32, 4, true, Routing::uniform, true);
    }
    if (ok && (argc==1 || extended || !strcmp(argv[1], "dense"))) {
        ok = dense(gpu, "q5_K", GGML_TYPE_Q5_K, 2048, 12288, 1024)
          && dense(gpu, "q8_0", GGML_TYPE_Q8_0, 4096, 2048, 1024)
          && dense(gpu, "q8_narrow", GGML_TYPE_Q8_0, 8192, 260, 1024)
          && dense(gpu, "q6_K", GGML_TYPE_Q6_K, 256, 8192, 1019)
          && dense(gpu, "q8_tail", GGML_TYPE_Q8_0, 288, 67, 213);
    }
    if (ok && projection) {
        ok = dense(gpu, "gate_2k", GGML_TYPE_Q5_K, 2048, 12288, 2048)
          && dense(gpu, "out_2k", GGML_TYPE_Q8_0, 4096, 2048, 2048)
          && dense(gpu, "narrow_2k", GGML_TYPE_Q8_0, 8192, 260, 2048)
          && dense(gpu, "q6_2k", GGML_TYPE_Q6_K, 256, 8192, 2048)
          && dense(gpu, "wide_2k", GGML_TYPE_Q8_0, 2048, 8192, 2048)
          && dense(gpu, "small_2k", GGML_TYPE_Q8_0, 2048, 512, 2048)
          && dense(gpu, "q5_edge", GGML_TYPE_Q5_K, 768, 133, 259)
          && dense(gpu, "q5_single_block", GGML_TYPE_Q5_K, 256, 65, 129);
    }
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
