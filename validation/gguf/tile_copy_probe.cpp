#include "prefill_trial.h"

static bool copy_case(ggml_backend_t gpu, const char * name, int x, int y,
                      int padding=0, int batches=1, int outer=1, bool transpose=true) {
    Trial t;
    auto * storage = ggml_new_tensor_4d(t.ctx, GGML_TYPE_F32, x + padding, y, batches, outer);
    auto * view = ggml_view_4d(t.ctx, storage, x, y, batches, outer,
                              storage->nb[1], storage->nb[2], storage->nb[3],
                              padding ? 4 : 0);
    auto * out = ggml_cont(t.ctx, transpose ? ggml_transpose(t.ctx, view) : view);
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    t.fill(storage,1);
    if (!t.run(gpu,out,name)) return false;
    std::vector<uint32_t> input(ggml_nelements(storage)), actual(ggml_nelements(out));
    ggml_backend_tensor_get(storage,input.data(),0,ggml_nbytes(storage));
    ggml_backend_tensor_get(out,actual.data(),0,ggml_nbytes(out));
    for (int b = 0; b < batches*outer; ++b)
        for (int j = 0; j < y; ++j)
            for (int i = 0; i < x; ++i) {
                const size_t src = (b*y+j)*(x+padding)+i+(padding != 0);
                const size_t dst = b*x*y+(transpose ? i*y+j : j*x+i);
                if (input[src] != actual[dst]) return false;
            }
    return true;
}

int main() {
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    Trial::sustained = true;
    bool ok = copy_case(gpu,"history",8192,2051)
           && copy_case(gpu,"square",1024,1024)
           && copy_case(gpu,"tail",129,65)
           && copy_case(gpu,"padding",511,1027,5)
           && copy_case(gpu,"batch",130,255,7,3,2)
           && copy_case(gpu,"boundary",64,64)
           && copy_case(gpu,"small",63,120)
           && copy_case(gpu,"short",120,63)
           && copy_case(gpu,"straight",129,255,1,2,1,false);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
