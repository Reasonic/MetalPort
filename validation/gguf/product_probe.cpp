// Compare a contiguous or padded gate with the two-dispatch reference.
// Force an independent operation between sigmoid and multiply when requested.
#include "prefill_trial.h"
#include <cstdlib>

static bool product(ggml_backend_t gpu, const char * name, int width, int heads,
                    int tokens, int padding, bool side, bool visible = false, bool square = false) {
    Trial t;
    auto * base = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, width*heads+padding, tokens);
    auto * z = ggml_view_3d(t.ctx, base, width, heads, tokens, width*4, base->nb[1], padding*4);
    auto * x = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, width, heads, tokens);
    auto * gate = ggml_sigmoid(t.ctx, z);
    if (visible) ggml_set_output(gate);
    auto * other = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, 4, tokens);
    auto * aux = side ? ggml_sigmoid(t.ctx, other) : nullptr;
    auto * out = ggml_mul(t.ctx, square ? gate : x, gate);
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    t.fill(base, 12);
    t.fill(x, 4);
    t.fill(other, 2);
    return t.run(gpu, out, name, aux, nullptr, side ? gate : nullptr)
        && (!side || digest(aux, name, "aux"))
        && (!visible || digest(gate, name, "gate"));
}

int main(int argc, char ** argv) {
    if (argc == 2 && !strcmp(argv[1], "timing")) Trial::sustained = true;
    if (unsetenv("GGML_METAL_FUSION_DEBUG")) return 1;
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    bool ok = product(gpu, "strided", 128, 32, 2048, 8192, true)
           && product(gpu, "contiguous", 256, 16, 2048, 0, false)
           && product(gpu, "other_width", 64, 24, 129, 512, true)
           && product(gpu, "unaligned", 128, 8, 257, 1, false)
           && product(gpu, "visible", 128, 8, 128, 0, true, true)
           && product(gpu, "square", 128, 8, 128, 0, false, false, true)
           && product(gpu, "short", 128, 8, 63, 0, true)
           && product(gpu, "tail", 128, 7, 128, 0, false);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
