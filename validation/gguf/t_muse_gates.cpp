// How much of the feed-forward work of a model with SiLU gates could be skipped? Counts on real text. Needs the GPU.
// usage: t_muse_gates MODEL.gguf TEXT... : the first 2,048 tokens of each text, 512 at a time
// The layer computes down(SiLU(gate) x up). If |SiLU(gate)| of a row is small for all tokens of a tile, its up row and its
// down column could be left out for that tile. Printed for tiles of 128, 16 and 1 tokens:
//   as stored   share of blocks of 64 neighbouring rows in which every value is below the limit
//   any order   share of single rows in which every value is below the limit. No order of the rows can do better
//   lost        share of the squared values of SiLU(gate) x up that skipping those single rows would drop
// Limits are absolute, or a part of the rms of SiLU(gate) in that layer.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
constexpr int L = 4, G = 3, TOKENS[G] = {128, 16, 1};
constexpr float LIMITS[L] = {0.003f, 0.01f, 0.03f, 0.1f};
struct Count { double blocks[2][G][L] = {}, rows[2][G][L] = {}, lost[2][G][L] = {}, all_blocks[G] = {}, all_rows[G] = {}, energy = 0, sum = 0, values = 0; int layers = 0; };
struct State { std::vector<float> gate; std::string layer; Count count; };

static void add(State & s, const std::vector<float> & product, int rows, int tokens) {
    Count & c = s.count;
    double sum = 0;
    for (float v : s.gate) sum += double(v)*v;
    for (float v : product) c.energy += double(v)*v;
    c.sum += sum; c.values += s.gate.size(); c.layers++;
    const float rms = std::sqrt(sum/s.gate.size());
    std::vector<float> top(rows), part(rows);
    for (int g = 0; g < G; ++g) for (int from = 0; from + TOKENS[g] <= tokens; from += TOKENS[g]) {
        std::fill(top.begin(), top.end(), 0.f); std::fill(part.begin(), part.end(), 0.f);
        for (int n = from; n < from + TOKENS[g]; ++n) for (int r = 0; r < rows; ++r) {
            const float v = product[size_t(n)*rows + r];
            top[r] = std::max(top[r], std::fabs(s.gate[size_t(n)*rows + r]));
            part[r] += v*v;
        }
        c.all_rows[g] += rows; c.all_blocks[g] += rows/64;
        for (int kind = 0; kind < 2; ++kind) for (int l = 0; l < L; ++l) {
            const float limit = LIMITS[l]*(kind ? rms : 1);
            for (int b = 0; b + 64 <= rows; b += 64) c.blocks[kind][g][l] += *std::max_element(top.begin() + b, top.begin() + b + 64) < limit;
            for (int r = 0; r < rows; ++r) if (top[r] < limit) { c.rows[kind][g][l]++; c.lost[kind][g][l] += part[r]; }
        }
    }
}

static bool watch(ggml_tensor * t, bool ask, void * data) {
    auto & s = *(State *) data;
    const bool gate = !strncmp(t->name, "ffn_gate-", 9), product = !strncmp(t->name, "ffn_swiglu-", 11);
    if (ask) return gate || product;
    if (t->type != GGML_TYPE_F32 || t->ne[1] < 128) return true;       // the last layer keeps the output rows only
    std::vector<float> values(ggml_nelements(t));
    ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
    if (gate) { for (float & v : values) v /= 1 + std::exp(-v); s.gate = std::move(values); s.layer = t->name + 9; }
    else if (product && s.layer == t->name + 11 && s.gate.size() == values.size()) add(s, values, t->ne[0], t->ne[1]);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }, nullptr);
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    State state;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2560; cp.n_batch = cp.n_ubatch = 512; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = watch; cp.cb_eval_user_data = &state;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    for (int a = 2; a < argc; ++a) {
        std::ifstream file(argv[a]);
        const std::string text((std::istreambuf_iterator<char>(file)), {});
        std::vector<llama_token> ids(text.size() + 8);
        const int got = llama_tokenize(llama_model_get_vocab(model), text.data(), text.size(), ids.data(), ids.size(), true, false);
        if (got < 2048) { printf("%s: only %d tokens\n", argv[a], got); return 1; }
        llama_memory_clear(llama_get_memory(ctx), true);
        state.count = {};
        for (int from = 0; from < 2048; from += 512) if (llama_decode(ctx, llama_batch_get_one(ids.data() + from, 512))) return 1;
        llama_synchronize(ctx);
        const Count & c = state.count;
        if (!c.layers) { printf("%s: the graph has no tensors with the expected names\n", argv[a]); return 1; }
        const char * name = strrchr(argv[a], '/');
        printf("%s: %d layer passes, rms of SiLU(gate) %.4f\n", name ? name + 1 : argv[a], c.layers, std::sqrt(c.sum/std::max(1., c.values)));
        for (int kind = 0; kind < 2; ++kind) for (int g = 0; g < G; ++g) for (int l = 0; l < L; ++l)
            printf("  %3d tokens  limit %.3f%s  as stored %6.2f%%  any order %6.2f%%  lost %.2e\n", TOKENS[g], LIMITS[l], kind ? " x rms" : "      ",
                100*c.blocks[kind][g][l]/c.all_blocks[g], 100*c.rows[kind][g][l]/c.all_rows[g], c.lost[kind][g][l]/c.energy);
        fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
}
