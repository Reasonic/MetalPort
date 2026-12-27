// Compare two independent outputs, with and without a shared input.
#include "prefill_trial.h"
#include <cstdlib>
#include <dlfcn.h>

static bool pair(ggml_backend_t gpu, const char * name, int k, int m, int n,
                 bool shared=true, bool pack_both=true) {
    Trial t;
    auto * a=ggml_new_tensor_2d(t.ctx,GGML_TYPE_Q8_0,k,m);
    auto * b=ggml_dup_tensor(t.ctx,a);
    auto * x=ggml_new_tensor_2d(t.ctx,GGML_TYPE_F32,k,n);
    auto * y=shared ? x : ggml_dup_tensor(t.ctx,x);
    auto * u=ggml_mul_mat(t.ctx,a,x);
    auto * v=ggml_mul_mat(t.ctx,b,y);
    ggml_set_name(v,"result_output");
    ggml_set_output(u);
    ggml_set_output(v);
    t.buf=ggml_backend_alloc_ctx_tensors(t.ctx,gpu);
    if (!t.buf) return false;
    std::vector<float> data(size_t(k)*m);
    std::vector<uint8_t> bytes(ggml_nbytes(a));
    for (auto * w : {a,b}) {
        for (auto & z:data) z=(int(t.rng()%8193)-4096)/4096.f;
        if (ggml_quantize_chunk(GGML_TYPE_Q8_0,data.data(),bytes.data(),0,m,k,nullptr)!=bytes.size()) return false;
        ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
    }
    t.fill(x,1);
    if (!shared) t.fill(y,1);
    using pack_fn=size_t (*)(const ggml_tensor *,size_t);
    const auto pack=reinterpret_cast<pack_fn>(dlsym(RTLD_DEFAULT,"mp_prepare_q8"));
    if (pack) {
        if (pack(a,bytes.size())) return false; // mutable buffer
        ggml_backend_buffer_set_usage(t.buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (pack(a,bytes.size()-1) || pack(x,bytes.size())) return false;
        if (!(m%2)) {
            if (pack(a,bytes.size())!=bytes.size() || pack(a,bytes.size())) return false;
            if (pack_both && pack(b,bytes.size())!=bytes.size()) return false;
        }
    }
    return t.run(gpu,v,name,u) && digest(u,name,"left");
}

int main() {
    if (setenv("MP_TRACE_VERIFY","1",1)) return 1;
    auto * gpu=ggml_backend_metal_init();
    if (!gpu) return 1;
    Trial::sustained=true;
    const bool ok=pair(gpu,"narrow",2048,512,4)
        && pair(gpu,"full",1024,3584,4)
        && pair(gpu,"unaligned",960,320,4)
        && pair(gpu,"eight",1536,768,8)
        && pair(gpu,"tail",1280,514,4)
        && pair(gpu,"independent",2048,512,4,false)
        && pair(gpu,"odd",1024,513,4)
        && pair(gpu,"three",1024,512,3)
        && pair(gpu,"one_pack",1024,512,4,true,false);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
