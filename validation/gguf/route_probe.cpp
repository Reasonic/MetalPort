// Exact tensor checks for short MoE and Q5 projections. Synthetic inputs only.
#include "expert_inputs.h"
#include <string>

static bool expert(ggml_backend_t gpu, bool down, const std::string & pattern,
                   int n=4, int m_override=0, int k_override=0) {
    Trial t;
    const int top = 8, experts = 32;
    const int k = k_override ? k_override : down ? 512 : 2048;
    const int m = m_override ? m_override : down ? 2048 : 512;
    const int stride = pattern == "padded" ? 12 : top;
    auto * a = ggml_new_tensor_3d(t.ctx, down ? GGML_TYPE_Q4_K : GGML_TYPE_IQ4_XS, k, m, experts);
    auto * x = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, k, down ? top : 1, n);
    auto * storage = ggml_new_tensor_2d(t.ctx, GGML_TYPE_I32, stride, n);
    auto * ids = stride == top ? storage : ggml_view_2d(t.ctx, storage, top, n, storage->nb[1], 0);
    auto * out = ggml_mul_mat_id(t.ctx, a, x, ids);
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    fill_expert(t, a);
    t.fill(x, 1);
    std::vector<int32_t> r(stride*n, -1);
    for (int i=0; i<n; ++i) {
        for (int j=0; j<top; ++j) {
            int id = (i*top+j)%experts;
            if (pattern == "shared") id = j;
            if (pattern == "mixed" || pattern == "padded") id = ((i*top+j)%21)*13%experts;
            if (pattern == "holes" && (j+i)%3 == 0) id = -1;
            r[i*stride+j] = id;
        }
    }
    ggml_backend_tensor_set(storage, r.data(), 0, ggml_nbytes(storage));
    return t.run(gpu, out, ((down ? "down_" : "gate_")+pattern).c_str());
}

static bool projection(ggml_backend_t gpu, int n, int k=2048, int m=12288) {
    Trial t;
    auto * a = ggml_new_tensor_2d(t.ctx, GGML_TYPE_Q5_K, k, m);
    auto * x = ggml_new_tensor_2d(t.ctx, GGML_TYPE_F32, k, n);
    auto * out = ggml_mul_mat(t.ctx, a, x);
    ggml_set_output(out);
    ggml_set_name(out, "result_output");
    t.buf = ggml_backend_alloc_ctx_tensors(t.ctx, gpu);
    if (!t.buf) return false;
    std::vector<float> values(m*k);
    for (float & v : values) v = (int(t.rng()%8193)-4096)/4096.f;
    std::vector<unsigned char> rows(ggml_nbytes(a));
    if (ggml_quantize_chunk(a->type, values.data(), rows.data(), 0, m, k, nullptr)!=rows.size()) return false;
    ggml_backend_tensor_set(a, rows.data(), 0, rows.size());
    t.fill(x, 1);
    const auto name = k == 2048 ? "q5_"+std::to_string(n) : "q5_tail";
    return t.run(gpu, out, name.c_str());
}

int main() {
    auto * gpu = ggml_backend_metal_init();
    if (!gpu) return 1;
    Trial::sustained = true;
    bool ok = true;
    for (bool down : {false, true}) {
        for (auto pattern : {"distinct","mixed","shared","padded","holes"})
            ok = ok && expert(gpu,down,pattern);
        ok = ok && expert(gpu,down,"short",2) && expert(gpu,down,"single",1)
                && expert(gpu,down,"long",8) && expert(gpu,down,"tail",4,516,768);
    }
    for (int n : {1,2,3,4,6,8}) ok = ok && projection(gpu,n);
    ok = ok && projection(gpu,4,768,514);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
