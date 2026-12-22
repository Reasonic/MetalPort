// Validate draft masking AND the target fallback on identical Q6_K tensors.
#include "prefill_trial.h"
#include <cstdlib>

static bool test(ggml_backend_t gpu, int rows, int cols, int markers,
                 int limit, const char * weight, const char * result) {
    constexpr int k = 256;
    Trial t;
    auto * w = ggml_new_tensor_2d(t.ctx, GGML_TYPE_Q6_K, k, rows);
    ggml_set_name(w, weight);
    auto * x = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, k, cols);
    auto * a = ggml_scale(t.ctx, x, 0.75f);
    auto * b = ggml_scale(t.ctx, a, 1.25f);
    auto * y = ggml_mul_mat(t.ctx, w, b);
    ggml_set_name(y, result);
    ggml_set_output(y);
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    std::vector<float> values(k * rows);
    for (auto & v : values) v = (int(t.rng()%8193) - 4096)/4096.f;
    std::vector<unsigned char> bytes(ggml_nbytes(w));
    if (ggml_quantize_chunk(w->type, values.data(), bytes.data(), 0, rows, k, nullptr) != bytes.size()) return false;
    ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
    t.fill(x, 1);
    auto * graph = ggml_new_graph(t.ctx);
    ggml_build_forward_expand(graph, y);
    std::vector<float> baseline(rows*cols), actual(rows*cols);
    auto evaluate = [&](std::vector<float> & scores) {
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_synchronize(gpu);
        ggml_backend_tensor_get(y, scores.data(), 0, ggml_nbytes(y));
        return true;
    };
    if (!evaluate(baseline)) return false;
    if (markers & 1) ggml_set_name(a, "mtp_hnorm-12");
    if (markers & 2) ggml_set_name(b, "mtp_eh_proj-12");
    if (!evaluate(actual)) return false;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(baseline[i])) return false;
        if (limit && int(i) >= limit) {
            if (actual[i] != -INFINITY) return false;
        } else if (std::memcmp(&actual[i], &baseline[i], sizeof(float))) {
            return false;
        }
    }
    return true;
}

int main() {
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    constexpr int rows = 16644; // 260 masked scores, including a four-lane final group
    constexpr auto weight = "output.weight";
    constexpr auto result = "result_output";
    if (setenv("MP_DRAFT_ROWS", "16384", 1)) return 1;
    bool ok = test(gpu, rows, 1, 3, 16384, weight, result)
           && test(gpu, rows, 1, 0, 0, weight, result)
           && test(gpu, rows, 1, 1, 0, weight, result)
           && test(gpu, rows, 1, 2, 0, weight, result)
           && test(gpu, rows, 4, 3, 0, weight, result)
           && test(gpu, rows, 1, 3, 0, "other.weight", result)
           && test(gpu, rows, 1, 3, 0, weight, "other")
           && test(gpu, 8192, 1, 3, 0, weight, result);
    if (setenv("MP_DRAFT_ROWS", "16383", 1)) return 1;
    ok = ok && test(gpu, rows, 1, 3, 0, weight, result);
    if (unsetenv("MP_DRAFT_ROWS")) return 1;
    ok = ok && test(gpu, rows, 1, 3, 0, weight, result);
    ggml_backend_free(gpu);
    if (ok) std::puts("10 draft and target checks passed");
    return ok ? 0 : 1;
}
