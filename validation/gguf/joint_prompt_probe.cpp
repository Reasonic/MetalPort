// Check the final down activation after a shared route map and private SwiGLU.
#include "expert_inputs.h"
#include <cstdlib>
#include <string>

static bool test(ggml_backend_t gpu, const char * name, int n, int k, int m,
                 int experts, int top, Routing routing) {
    Trial t;
    auto * gate = ggml_new_tensor_3d(t.ctx, GGML_TYPE_IQ4_XS, k, m, experts);
    auto * up = ggml_dup_tensor(t.ctx, gate);
    auto * down = ggml_new_tensor_3d(t.ctx, GGML_TYPE_Q4_K, m, k, experts);
    auto * x = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, k, 1, n);
    auto * storage = ggml_new_tensor_2d(t.ctx, GGML_TYPE_I32, top+3, n);
    auto * ids = ggml_view_2d(t.ctx, storage, top, n, storage->nb[1], 0);
    auto * a = ggml_mul_mat_id(t.ctx, gate, x, ids);
    auto * b = ggml_mul_mat_id(t.ctx, up, x, ids);
    auto * y = ggml_swiglu_split(t.ctx, a, b);
    if (std::string(name) == "visible") ggml_set_output(y);
    auto * out = ggml_mul_mat_id(t.ctx, down, y, ids);
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    for (auto * w : {gate, up, down}) fill_expert(t, w);
    t.fill(x, 1);
    if (!fill_routes(t, storage, top, experts, routing)) return false;
    auto * graph = ggml_new_graph(t.ctx);
    ggml_build_forward_expand(graph, out);
    if (setenv("MP_TRACE_VERIFY", "1", 1)) return false;
    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_synchronize(gpu);
    if (unsetenv("MP_TRACE_VERIFY")) return false;
    return t.run(gpu, out, name);
}

int main() {
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    bool ok = test(gpu, "uniform", 2048, 2048, 512, 256, 8, Routing::uniform)
        && test(gpu, "skew", 2048, 2048, 512, 256, 8, Routing::skew)
        && test(gpu, "boundary", 513, 1024, 768, 64, 4, Routing::boundary)
        && test(gpu, "empty", 256, 768, 512, 32, 2, Routing::skipped)
        && test(gpu, "single", 257, 768, 512, 32, 2, Routing::single)
        && test(gpu, "visible", 256, 512, 512, 32, 4, Routing::uniform)
        && test(gpu, "short", 255, 512, 512, 32, 4, Routing::uniform);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
