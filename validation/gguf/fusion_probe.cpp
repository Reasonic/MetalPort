#include "prefill_trial.h"
#include <cstdlib>

static bool test_stream(ggml_backend_t gpu, const char * name, int channels, int tokens,
                        int padding, bool keep = false, bool separate = false) {
    Trial t;
    auto * state = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, 3, channels);
    auto * base = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, channels+padding, tokens);
    auto * x = ggml_view_2d(t.ctx, base, channels, tokens, base->nb[1], 0);
    auto * cat = ggml_concat(t.ctx, state, ggml_transpose(t.ctx, x), 0);
    if (keep) ggml_set_output(cat);
    auto * tail = ggml_view_2d(t.ctx, cat, 3, channels, cat->nb[1], tokens*sizeof(float));
    auto * cache = ggml_cpy(t.ctx, tail, separate ? ggml_dup_tensor(t.ctx, state) : state);
    auto * filter = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, 4, channels);
    auto * y = ggml_silu(t.ctx, ggml_ssm_conv(t.ctx, cat, filter));
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    t.fill(state, 0.5f);
    t.fill(base, 2);
    t.fill(filter, 1);
    return t.run(gpu, y, name, cache, state) && digest(cache, name, "cache")
        && (!keep || digest(cat, name, "cat")) && (!separate || digest(state, name, "original"));
}

static bool test_gate(ggml_backend_t gpu, const char * name, int k, int width, int n, bool keep = false, int split = 1) {
    Trial t;
    auto * w = ggml_new_tensor_2d(t.ctx, GGML_TYPE_Q6_K, k, width*4/split);
    auto * b = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, k, n*split);
    auto * x = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, width, 4, n);
    auto * mm = ggml_mul_mat(t.ctx, w, b);
    if (keep) ggml_set_output(mm);
    auto * gate = ggml_reshape_3d(t.ctx, mm, width, 4, n);
    auto * y = ggml_dsv4_hc_pre_gated(t.ctx, x, gate, 0.25f);
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    std::vector<float> values(ggml_nelements(w));
    for (float & v : values) v = (int(t.rng()%8193)-4096)/16384.f;
    std::vector<unsigned char> bytes(ggml_nbytes(w));
    if (ggml_quantize_chunk(w->type, values.data(), bytes.data(), 0, width*4/split, k, nullptr) != bytes.size()) return false;
    ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
    t.fill(x, 1);
    t.fill(b, 0.75f);
    return t.run(gpu, y, name) && (!keep || digest(mm, name, "mm"));
}

static bool test_residual(ggml_backend_t gpu, const char * name, int width, int tokens,
                          int streams, bool broadcast, bool keep_norm = false) {
    Trial t;
    auto * x = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, width, tokens);
    auto * r = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, width, streams, tokens);
    auto * coeff = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, streams, tokens);
    auto * w = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, width, broadcast ? 1 : streams);
    auto * update = streams == 1 ? ggml_add(t.ctx, r, ggml_reshape_3d(t.ctx, x, width, 1, tokens))
                                 : ggml_dsv4_hc_post(t.ctx, x, r, coeff, nullptr);
    ggml_set_output(update);
    auto * norm = ggml_rms_norm(t.ctx, update, 1e-6f);
    if (keep_norm) ggml_set_output(norm);
    auto * out = ggml_mul(t.ctx, norm, w);
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    t.fill(x, 3);
    t.fill(r, 2);
    t.fill(coeff, 0.9f, 0.8f);
    t.fill(w, 0.25f, 1);
    if (!t.run(gpu, out, name)) return false;
    return digest(update, name, "residual") && (!keep_norm || digest(norm, name, "norm"));
}

int main(int argc, char ** argv) {
    // Dispatch counters change command scheduling. Use them only for coverage.
    const bool tiles = argc == 2 && !strcmp(argv[1], "gate-tiles");
    if (tiles) {
        Trial::sustained = true;
        if (unsetenv("GGML_METAL_FUSION_DEBUG")) return 1;
    } else if (argc == 1) {
        if (setenv("GGML_METAL_FUSION_DEBUG", "1", 1)) return 1;
    } else if (argc == 2 && (!strcmp(argv[1], "timing") || !strcmp(argv[1], "quick"))) {
        Trial::sustained = !strcmp(argv[1], "timing");
        if (unsetenv("GGML_METAL_FUSION_DEBUG")) return 1;
    } else {
        return 1;
    }
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    if (tiles) {
        const bool ok = test_gate(gpu, "project", 256, 2048, 2048)
                     && test_gate(gpu, "end", 256, 2048, 2044)
                     && test_gate(gpu, "middle", 512, 1024, 1024)
                     && test_gate(gpu, "odd", 512, 1024, 257)
                     && test_gate(gpu, "deep", 1024, 1024, 64)
                     && test_gate(gpu, "below", 256, 512, 63)
                     && test_gate(gpu, "live", 256, 512, 129, true);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    bool ok = test_stream(gpu, "conv", 8192, 2048, 4096)
           && test_stream(gpu, "partial", 131, 67, 5)
           && test_stream(gpu, "short", 256, 4, 0)
           && test_stream(gpu, "exposed", 256, 64, 0, true)
           && test_stream(gpu, "separate", 256, 64, 0, false, true)
           && test_gate(gpu, "project", 256, 2048, 2048)
           && test_gate(gpu, "odd", 512, 1024, 257)
           && test_gate(gpu, "reshaped", 256, 512, 128, false, 2)
           && test_gate(gpu, "full_grid", 1024, 1024, 64)
           && test_gate(gpu, "boundary", 1024, 192, 64)
           && test_gate(gpu, "tiny", 256, 512, 63)
           && test_gate(gpu, "live", 256, 512, 129, true)
           && test_residual(gpu, "streams", 2048, 2048, 4, false)
           && test_residual(gpu, "shared", 1024, 513, 4, true)
           && test_residual(gpu, "resnet", 2048, 2048, 1, true)
           && test_residual(gpu, "small", 128, 32, 1, true)
           && test_residual(gpu, "tail", 132, 97, 4, false)
           && test_residual(gpu, "visible", 512, 128, 4, false, true)
           && test_residual(gpu, "decode", 2048, 1, 4, true);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
