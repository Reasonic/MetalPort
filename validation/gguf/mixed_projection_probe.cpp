// Mixed-format pairs and ineligible neighbors, including independent inputs.
#include "prefill_trial.h"
#include <cstdlib>

static bool measure(ggml_backend_t gpu,const char * name,int k,int m,int n,int width,
                    ggml_type left,ggml_type right,bool share=true) {
    Trial t;
    auto * x=ggml_new_tensor_2d(t.ctx,GGML_TYPE_F32,k,width);
    auto * y=share ? x : ggml_dup_tensor(t.ctx,x);
    auto * a=ggml_new_tensor_2d(t.ctx,left,k,m);
    auto * b=ggml_new_tensor_2d(t.ctx,right,k,n);
    auto * u=ggml_mul_mat(t.ctx,a,x);
    auto * v=ggml_mul_mat(t.ctx,b,y);
    ggml_set_output(u);
    ggml_set_output(v);
    ggml_set_name(v,"result_output");
    t.buf=ggml_backend_alloc_ctx_tensors(t.ctx,gpu);
    if (!t.buf) return false;
    for (auto * w:{a,b}) {
        std::vector<float> data(ggml_nelements(w));
        for (auto & val:data) val=(int(t.rng()%8193)-4096)/4096.f;
        std::vector<uint8_t> bytes(ggml_nbytes(w));
        if (ggml_quantize_chunk(w->type,data.data(),bytes.data(),0,w->ne[1],k,nullptr)!=bytes.size()) return false;
        ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
    }
    t.fill(x,1);
    if (x!=y) t.fill(y,1);
    return t.run(gpu,v,name,u) && digest(u,name,"left");
}

int main() {
    if (setenv("MP_TRACE_VERIFY","1",1)) return 1;
    auto * gpu=ggml_backend_metal_init();
    if (!gpu) return 1;
    constexpr auto five=GGML_TYPE_Q5_K, six=GGML_TYPE_Q6_K;
    Trial::sustained=true;
    const bool ok=measure(gpu,"query",1536,1536,256,4,five,six)
        && measure(gpu,"kv",1536,256,256,4,six,five)
        && measure(gpu,"gate",1536,8960,8960,4,five,five)
        && measure(gpu,"unequal",1280,512,2560,8,six,five)
        && measure(gpu,"both",2048,1032,520,8,six,six)
        && measure(gpu,"short",1024,256,512,3,five,six)
        && measure(gpu,"tail",1024,257,256,4,five,six)
        && measure(gpu,"distinct",1024,256,256,4,five,six,false);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
