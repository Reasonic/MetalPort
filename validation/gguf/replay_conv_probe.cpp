#include "prefill_trial.h"
#include <cstdlib>

static bool test(ggml_backend_t gpu, const char * name, int channels, int tokens,
                 int padding=0, bool keep=false, bool activate=true, int taps=4, int batch=1) {
    Trial t;
    auto * base = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, channels+padding, tokens+taps-1, batch);
    auto * cols = ggml_view_3d(t.ctx, base, channels, tokens+taps-1, batch, base->nb[1], base->nb[2], 0);
    auto * copy = ggml_cont(t.ctx, ggml_transpose(t.ctx, cols));
    if (keep) ggml_set_output(copy);
    auto * filter = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, taps, channels);
    auto * conv = ggml_ssm_conv(t.ctx, copy, filter);
    auto * y = activate ? ggml_silu(t.ctx, conv) : conv;
    auto * tail = ggml_view_3d(t.ctx, cols, channels, taps-1, batch, cols->nb[1], cols->nb[2], tokens*cols->nb[1]);
    auto * cache = ggml_cpy(t.ctx, tail, ggml_dup_tensor(t.ctx, tail));
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    t.fill(base, 2);
    t.fill(filter, 1);
    return t.run(gpu,y,name,cache) && digest(cache,name,"cache")
        && (!keep || digest(copy,name,"copy"));
}

int main() {
    if (setenv("MP_TRACE_COPY","1",1)) return 1;
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    Trial::sustained = true;
    const bool ok = test(gpu,"history",8192,2048)
        && test(gpu,"padded",1024,512,3)
        && test(gpu,"tail",137,77)
        && test(gpu,"minimum",64,64)
        && test(gpu,"short",128,63)
        && test(gpu,"single",64,1)
        && test(gpu,"keep",128,128,0,true)
        && test(gpu,"raw",128,128,0,false,false)
        && test(gpu,"wide",128,128,0,false,true,8)
        && test(gpu,"batch",128,128,0,false,true,4,2);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
