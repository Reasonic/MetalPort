// Does the way weights are loaded change GPU speed? pages MODEL IDS_FILE LOAD_MODE REPEATS
// Prints prompt chunk times, then the time of four-token steps, then a hash of every score seen.
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
int main(int argc, char ** argv) {
    if (argc != 5) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = (llama_load_mode) atoi(argv[3]);
    llama_model_tensor_buft_override cpu[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    mp.tensor_buft_overrides = cpu;
    auto start = Clock::now();
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    printf("load %.0f ms\n", since(start));
    std::ifstream file(argv[2]);
    int n = 0, skip = 0;
    file >> n >> skip;
    std::vector<llama_token> ids(n);
    for (auto & id : ids) file >> id;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model)), chunks = n/2048 - 1, steps = 96;
    auto cp = llama_context_default_params();
    cp.n_ctx = n + 64;
    cp.n_batch = cp.n_ubatch = 2048;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    uint64_t hash = 1469598103934665603ull;
    auto add = [&](const float * p) { for (int i = 0; i < vocab; ++i) { uint32_t u; memcpy(&u, p + i, 4); hash = (hash ^ u)*1099511628211ull; } };
    const int repeats = atoi(argv[4]);
    std::vector<double> best(chunks, 1e9), step;
    for (int r = 0; r <= repeats; ++r) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int c = 0; c < chunks; ++c) {
            llama_synchronize(ctx);
            auto t = Clock::now();
            if (llama_decode(ctx, llama_batch_get_one(ids.data() + 2048*c, 2048))) return 1;
            llama_synchronize(ctx);
            if (r) best[c] = std::min(best[c], since(t));
        }
        add(llama_get_logits_ith(ctx, -1));
        auto b = llama_batch_init(4, 0, 1);
        for (int s = 0; s < steps; ++s) {
            b.n_tokens = 4;
            for (int i = 0; i < 4; ++i) { b.token[i] = ids[chunks*2048 + 4*s + i]; b.pos[i] = chunks*2048 + 4*s + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
            auto t = Clock::now();
            if (llama_decode(ctx, b)) return 1;
            llama_synchronize(ctx);
            if (r) step.push_back(since(t));
            if (s % 16 == 0) for (int i = 0; i < 4; ++i) add(llama_get_logits_ith(ctx, i));
        }
        llama_batch_free(b);
    }
    double sum = 0;
    for (double x : best) { printf("%.1f ", x); sum += x; }
    std::sort(step.begin(), step.end());
    printf("| total %.1f | four tokens median %.3f best %.3f | hash %016llx\n", sum, step[step.size()/2], step[0], (unsigned long long) hash);
    fflush(stdout);
    llama_free(ctx);
    llama_model_free(model);
}
