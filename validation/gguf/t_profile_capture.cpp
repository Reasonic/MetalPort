// Save real residual streams and the weights of their mixes for t_profile_stream. Run it with an exact build.
// t_profile_capture MODEL IDS_FILE OUT STEP: 1,024 tokens from position 4,096, every STEP-th residual update.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
struct State {
    FILE * out; int step, seen = 0, saved = 0; bool on = false;
    const ggml_tensor * post = nullptr, * mul = nullptr, * raw = nullptr, * lo = nullptr, * gate = nullptr;
    bool ready = false;
    std::vector<char> data, gamma, down; float first = 0;
};
static const ggml_tensor * root(const ggml_tensor * t) { while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) t = t->src[0]; return t; }
static std::vector<char> bytes(const ggml_tensor * t) { std::vector<char> x(ggml_nbytes(t)); ggml_backend_tensor_get(t, x.data(), 0, x.size()); return x; }
static bool look(ggml_tensor * t, bool ask, void * user) {
    auto & s = *(State *) user;
    if (!s.on) return false;
    if (!ask) { if (t == s.post) { s.data = bytes(t); s.ready = true; } return true; }
    if (t->op == GGML_OP_DSV4_HC_POST && t->ne[2] == 1024 && !t->src[3]) {
        if (s.seen++ % s.step || s.post) return false;
        s.post = t; s.mul = s.raw = s.lo = s.gate = nullptr; s.ready = false;
        return true;
    }
    if (!s.post) return false;
    if (t->op == GGML_OP_MUL && t->src[0]->op == GGML_OP_RMS_NORM && t->src[0]->src[0] == s.post && t->src[1]->ne[0] == 2048 && t->src[1]->ne[1] == 4) { s.mul = t; s.gamma = bytes(t->src[1]); }
    else if (t->op == GGML_OP_MUL_MAT && s.mul && root(t->src[1]) == s.mul && t->src[0]->type == GGML_TYPE_Q8_0) { s.raw = t; s.down = bytes(t->src[0]); }
    else if (t->op == GGML_OP_SCALE && s.raw && root(t->src[0]) == s.raw) memcpy(&s.first, t->op_params, 4);
    else if (t->op == GGML_OP_MUL_MAT && s.raw && t->src[0]->type == GGML_TYPE_Q6_K && t->src[0]->ne[0] == 256 && t->src[0]->ne[1] == 8192 && !s.gate) { s.gate = t; s.lo = t->src[0]; }
    else if (t->op == GGML_OP_DSV4_HC_PRE && s.gate && root(t->src[0]) == s.mul && root(t->src[1]) == s.gate) {
        if (!s.ready) { fprintf(stderr, "update not read yet\n"); exit(1); }
        auto up = bytes(s.lo);
        char name[64] = {}; snprintf(name, sizeof(name), "%s", s.lo->name);
        float scales[2] = {s.first, 0}; memcpy(&scales[1], t->op_params, 4);
        const size_t sizes[4] = {s.data.size(), s.gamma.size(), s.down.size(), up.size()};
        fwrite(name, 1, 64, s.out); fwrite(scales, 4, 2, s.out); fwrite(sizes, 8, 4, s.out);
        for (const std::vector<char> * x : {&s.data, &s.gamma, &s.down, &up}) if (fwrite(x->data(), 1, x->size(), s.out) != x->size()) exit(1);
        s.post = nullptr; ++s.saved;
    }
    return false;
}
int main(int argc, char ** argv) {
    if (argc < 5) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    std::ifstream file(argv[2]);
    int n = 0, skip = 0; file >> n >> skip;
    std::vector<llama_token> ids(n); for (auto & id : ids) file >> id;
    State s; s.out = fopen(argv[3], "wb"); s.step = atoi(argv[4]);
    if (!model || !s.out || n < 5120) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = cp.n_ubatch = 1024; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.n_rs_seq = 7;
    cp.cb_eval = look; cp.cb_eval_user_data = &s;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    for (int c = 0; c < 5; ++c) { s.on = c == 4; if (llama_decode(ctx, llama_batch_get_one(ids.data() + 1024*c, 1024))) return 1; llama_synchronize(ctx); }
    printf("updates %d saved %d\n", s.seen, s.saved);
    const bool good = !fclose(s.out) && s.saved;
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return good ? 0 : 1;
}
