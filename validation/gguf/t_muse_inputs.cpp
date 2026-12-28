// Writes the inputs of the large products of Muse or Qwen3.5 on real text, for t_muse_flat.py. Needs the GPU.
// usage: t_muse_inputs MODEL.gguf OUT.bin TEXT... : the first 2,048 tokens of each text; layers 0, 1, 2, then every fifth, and the last two
// One record for each text, layer and kind: 5 int32 (text, layer, kind, tokens, columns), the positions, then the values as float.
// Kinds: 0 before gate and up, 1 before down, 2 before q, k, v and the attention gate, 3 before o.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>
// Qwen3.5 calls the first one attn_post_norm; main changes the list. Its attention is left out.
static std::vector<const char *> NAMES = {"ffn_norm-", "ffn_swiglu-", "attn_norm-", "attn_gated-"};
constexpr int TOKENS = 2048, KEEP = 64, BATCH = 512;
struct State { FILE * out; int text = 0, from = 0, layers = 0; std::map<std::pair<int, int>, std::vector<float>> kept; };

static int position(int i) { return i < 4 ? i : (i - 3)*(TOKENS - 4)/(KEEP - 4) + 3; }      // the first four tokens, then evenly spread
static bool watch(ggml_tensor * t, bool ask, void * data) {
    auto & s = *(State *) data;
    int kind = -1;
    for (int k = 0; k < int(NAMES.size()); ++k) if (!strncmp(t->name, NAMES[k], strlen(NAMES[k]))) kind = k;
    const int layer = kind < 0 ? -1 : atoi(strrchr(t->name, '-') + 1);
    const bool wanted = kind >= 0 && (layer < 3 || layer%5 == 0 || layer >= s.layers - 2);
    if (ask) return wanted;
    if (t->type != GGML_TYPE_F32 || t->ne[1] != BATCH) return true;        // the last layer keeps the output rows only
    auto & rows = s.kept[{layer, kind}];
    for (int i = 0; i < KEEP; ++i) if (position(i) >= s.from && position(i) < s.from + BATCH) {
        const size_t at = rows.size(); rows.resize(at + t->ne[0]);
        ggml_backend_tensor_get(t, &rows[at], (position(i) - s.from)*t->nb[1], t->ne[0]*sizeof(float));
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }, nullptr);
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    State state; state.out = fopen(argv[2], "wb");
    if (!model || !state.out) return 1;
    state.layers = llama_model_n_layer(model);
    char arch[64] = "";
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    if (!strncmp(arch, "qwen35", 6)) NAMES = {"attn_post_norm-", "ffn_swiglu-"};
    auto cp = llama_context_default_params();
    cp.n_ctx = TOKENS + BATCH; cp.n_batch = cp.n_ubatch = BATCH; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = watch; cp.cb_eval_user_data = &state;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    for (int a = 3; a < argc; ++a, ++state.text) {
        std::ifstream file(argv[a]);
        const std::string text((std::istreambuf_iterator<char>(file)), {});
        std::vector<llama_token> ids(text.size() + 8);
        const int got = llama_tokenize(llama_model_get_vocab(model), text.data(), text.size(), ids.data(), ids.size(), true, false);
        if (got < TOKENS) { printf("%s: only %d tokens\n", argv[a], got); return 1; }
        llama_memory_clear(llama_get_memory(ctx), true);
        state.kept.clear();
        for (state.from = 0; state.from < TOKENS; state.from += BATCH) if (llama_decode(ctx, llama_batch_get_one(ids.data() + state.from, BATCH))) return 1;
        llama_synchronize(ctx);
        int records = 0;
        for (auto & k : state.kept) {
            if (k.second.size() % KEEP) return 1;
            const int32_t head[5] = {state.text, k.first.first, k.first.second, KEEP, int(k.second.size()/KEEP)};
            fwrite(head, 4, 5, state.out);
            for (int i = 0; i < KEEP; ++i) { const int32_t p = position(i); fwrite(&p, 4, 1, state.out); }
            fwrite(k.second.data(), 4, k.second.size(), state.out); ++records;
        }
        printf("%s: %d records\n", argv[a], records);
        if (!records) return 1;
    }
    fclose(state.out);
    llama_free(ctx);
    llama_model_free(model);
}
