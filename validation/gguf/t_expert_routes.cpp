// Save the expert IDs each layer picked in one 2,048-token prompt chunk. routes MODEL IDS_FILE OUT CHUNK...
// MP_STEP sets another chunk size.
// OUT: int32 layers, tokens, slots, experts, then [chunk][layer][token][slot].
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
static const int step = std::getenv("MP_STEP") ? atoi(std::getenv("MP_STEP")) : 2048;
struct Grab { bool on = false; std::vector<int32_t> ids; int layers = 0, slots = 0, tokens = 0, experts = 0; std::string shapes; };
static bool wanted(const ggml_tensor * t) {
    return t->op == GGML_OP_MUL_MAT_ID && strstr(t->name, "ffn_moe_down") && !strstr(t->name, "biased");
}
static bool look(ggml_tensor * t, bool ask, void * data) {
    auto & g = *(Grab *) data;
    if (ask) return g.on && wanted(t);
    if (!g.on || !wanted(t)) return true;
    auto * s = t->src[2];
    const int n0 = s->ne[0], n1 = s->ne[1];
    if (n1 != step) return true; // the last layer keeps output tokens only
    std::vector<char> raw(ggml_nbytes(s));
    ggml_backend_tensor_get(s, raw.data(), 0, raw.size());
    for (int j = 0; j < n1; ++j) for (int i = 0; i < n0; ++i) g.ids.push_back(*(int32_t *)(raw.data() + j*s->nb[1] + i*s->nb[0]));
    if (!g.layers) {
        char b[300];
        snprintf(b, sizeof b, "%s w %s %lld %lld %lld out %lld %lld %lld ids %lld %lld", t->name, ggml_type_name(t->src[0]->type), t->src[0]->ne[0], t->src[0]->ne[1], t->src[0]->ne[2], t->ne[0], t->ne[1], t->ne[2], s->ne[0], s->ne[1]);
        g.shapes = b;
    }
    g.layers++; g.slots = n0; g.tokens = n1; g.experts = t->src[0]->ne[2];
    return true;
}
int main(int argc, char ** argv) {
    if (argc < 5) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    std::ifstream file(argv[2]);
    int n = 0, skip = 0;
    file >> n >> skip;
    std::vector<llama_token> ids(n);
    for (auto & id : ids) file >> id;
    Grab grab;
    auto cp = llama_context_default_params();
    cp.n_ctx = n + 64;
    cp.n_batch = cp.n_ubatch = step;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = look;
    cp.cb_eval_user_data = &grab;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    std::vector<int> chunks;
    for (int i = 4; i < argc; ++i) chunks.push_back(atoi(argv[i]));
    const int last = *std::max_element(chunks.begin(), chunks.end());
    std::vector<int32_t> all;
    int head[4] = {};
    for (int c = 0; c <= last; ++c) {
        grab = {};
        grab.on = std::count(chunks.begin(), chunks.end(), c);
        if (llama_decode(ctx, llama_batch_get_one(ids.data() + step*c, step))) return 1;
        llama_synchronize(ctx);
        if (!grab.on) continue;
        printf("chunk %d layers %d tokens %d slots %d experts %d | %s\n", c, grab.layers, grab.tokens, grab.slots, grab.experts, grab.shapes.c_str());
        head[0] = grab.layers; head[1] = grab.tokens; head[2] = grab.slots; head[3] = grab.experts;
        all.insert(all.end(), grab.ids.begin(), grab.ids.end());
        long tiles64 = 0, tiles128 = 0, runs16 = 0, live = 0, top = 0, holes = 0;
        for (int l = 0; l < grab.layers; ++l) {
            std::vector<int> count(grab.experts);
            for (int i = 0; i < grab.tokens*grab.slots; ++i) { const int e = grab.ids[size_t(l)*grab.tokens*grab.slots + i]; if (e >= 0) count[e]++; else holes++; }
            long t64 = 0, t128 = 0, r16 = 0, on = 0, m = 0;
            for (int x : count) { t64 += (x + 63)/64; t128 += (x + 127)/128; r16 += (x + 15)/16; on += x > 0; m = std::max<long>(m, x); }
            if (l % 5 == 0) printf("  layer %d live %ld max %ld tiles64 %ld tiles128 %ld runs16 %ld\n", l, on, m, t64, t128, r16);
            tiles64 += t64; tiles128 += t128; runs16 += r16; live += on; top += m;
        }
        printf("  mean live %.1f max %.1f tiles64 %.1f tiles128 %.1f runs16 %.1f holes %ld\n", double(live)/grab.layers, double(top)/grab.layers, double(tiles64)/grab.layers, double(tiles128)/grab.layers, double(runs16)/grab.layers, holes);
    }
    if (FILE * f = fopen(argv[3], "wb")) { fwrite(head, 4, 4, f); fwrite(all.data(), 4, all.size(), f); fclose(f); }
    llama_free(ctx);
    llama_model_free(model);
}
