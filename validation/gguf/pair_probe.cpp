// Compare the full expert chain, including consumer and routing fallbacks.
#include "expert_inputs.h"
#include <cstdlib>

enum class Graph { pair, other_ids, other_x, mixed_types, visible, extra_use, geglu };

static bool test_pair(ggml_backend_t gpu, const char * name, int n, int k, int m,
                      int experts, int top, Routing routing, bool q4 = false,
                      bool padded = false, Graph graph = Graph::pair) {
    Trial t;
    const auto type = q4 ? GGML_TYPE_Q4_K : GGML_TYPE_IQ4_XS;
    auto * a = ggml_new_tensor_3d(t.ctx, type, k, m, experts);
    auto * b = ggml_new_tensor_3d(t.ctx, graph == Graph::mixed_types ? GGML_TYPE_Q4_K : type, k, m, experts);
    auto * x = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, k, padded ? top : 1, n);
    auto * other = graph == Graph::other_x ? ggml_dup_tensor(t.ctx, x) : x;
    auto * storage = ggml_new_tensor_2d(t.ctx, GGML_TYPE_I32, top + (padded ? 4 : 0), n);
    auto * ids = padded ? ggml_view_2d(t.ctx, storage, top, n, storage->nb[1], 0) : storage;
    auto * ids2 = graph == Graph::other_ids ? ggml_dup_tensor(t.ctx, ids) : ids;
    auto * gate = ggml_mul_mat_id(t.ctx, a, x, ids);
    auto * up = ggml_mul_mat_id(t.ctx, b, other, ids2);
    if (graph == Graph::visible) ggml_set_output(gate);
    auto * out = graph == Graph::geglu ? ggml_geglu_split(t.ctx, gate, up) : ggml_swiglu_split(t.ctx, gate, up);
    if (graph == Graph::extra_use) out = ggml_add(t.ctx, out, up);

    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    fill_expert(t, a);
    fill_expert(t, b);
    t.fill(x, 1);
    if (other != x) t.fill(other, 0.5f);
    if (!fill_routes(t, storage, top, experts, routing)) return false;
    if (ids2 != ids && !fill_routes(t, ids2, top, experts, routing)) return false;
    return t.run(gpu, out, name) && (graph != Graph::visible || digest(gate, name, "gate"));
}

int main(int argc, char ** argv) {
    if (argc == 2 && !strcmp(argv[1], "storage")) {
        if (unsetenv("GGML_METAL_FUSION_DEBUG")) return 1;
        auto * gpu = ggml_backend_metal_init();
        if (!gpu) return 1;
        // With two routes and 256 columns, the gate has exactly enough
        // space for 1024 half inputs per token. The next block must fall back.
        bool ok = test_pair(gpu, "exact", 513, 1024, 256, 32, 2, Routing::boundary)
               && test_pair(gpu, "insufficient", 513, 1280, 256, 32, 2, Routing::boundary)
               && test_pair(gpu, "ragged", 257, 768, 259, 32, 4, Routing::boundary)
               && test_pair(gpu, "holes", 256, 512, 384, 32, 4, Routing::skipped)
               && test_pair(gpu, "many_experts", 511, 1536, 512, 64, 4, Routing::skew)
               && test_pair(gpu, "visible_large", 257, 1024, 512, 32, 4, Routing::uniform,
                            false, false, Graph::visible);
        ggml_backend_free(gpu);
        return ok ? 0 : 1;
    }
    if (argc == 1) {
        if (setenv("GGML_METAL_FUSION_DEBUG", "1", 1)) return 1;
    } else if (argc == 2 && (!strcmp(argv[1], "timing") || !strcmp(argv[1], "quick"))) {
        Trial::sustained = !strcmp(argv[1], "timing");
        if (unsetenv("GGML_METAL_FUSION_DEBUG")) return 1;
    } else {
        return 1;
    }
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    auto fallback = [&](const char * name, Graph graph) {
        return test_pair(gpu, name, 256, 512, 128, 32, 4, Routing::uniform, false, false, graph);
    };
    bool ok = test_pair(gpu, "skew", 2048, 2048, 512, 256, 8, Routing::skew)
           && test_pair(gpu, "uniform", 2048, 2048, 512, 256, 8, Routing::uniform)
           && test_pair(gpu, "q4", 1024, 1024, 768, 64, 4, Routing::uniform, true)
           && test_pair(gpu, "padded", 513, 768, 259, 32, 4, Routing::boundary, false, true)
           && test_pair(gpu, "q4_tail", 257, 512, 133, 32, 4, Routing::boundary, true, true)
           && test_pair(gpu, "skipped", 256, 512, 128, 32, 4, Routing::skipped)
           && test_pair(gpu, "one", 256, 512, 128, 32, 4, Routing::single)
           && test_pair(gpu, "short", 255, 512, 128, 32, 4, Routing::uniform)
           && test_pair(gpu, "small", 256, 256, 128, 32, 4, Routing::uniform)
           && fallback("other_ids", Graph::other_ids)
           && fallback("other_x", Graph::other_x)
           && fallback("mixed_types", Graph::mixed_types)
           && fallback("visible", Graph::visible)
           && fallback("extra_use", Graph::extra_use)
           && fallback("geglu", Graph::geglu);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
