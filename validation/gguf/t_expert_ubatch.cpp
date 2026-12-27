// Prompt time with other chunk sizes, with the rollback rows of a real request.
// t_expert_ubatch MODEL IDS_FILE REPEATS CHUNK. Prints the median per chunk in ms, and a hash over the scores
// at every 8,192nd token, which all chunk sizes share.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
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
    auto cp = llama_context_default_params();
    cp.n_ctx = n + 64;
    const int step = atoi(argv[4]);
    cp.n_batch = cp.n_ubatch = step;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_rs_seq = 7;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    std::vector<std::vector<double>> best(n/step);
    unsigned long long first = 0;
    bool same = true;
    const int repeats = argc > 3 ? atoi(argv[3]) : 2;
    for (int r = 0; r <= repeats; ++r) { // the first pass warms up pipelines
        unsigned long long hash = 1469598103934665603ull;
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t c = 0; c < best.size(); ++c) {
            llama_synchronize(ctx);
            auto t = std::chrono::steady_clock::now();
            if (llama_decode(ctx, llama_batch_get_one(ids.data() + step*c, step))) return 1;
            llama_synchronize(ctx);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            if (r) best[c].push_back(ms);
            if ((c + 1)*step % 8192) continue;
            const auto * p = (const unsigned char *)llama_get_logits_ith(ctx, -1);
            const size_t bytes = 4*size_t(llama_vocab_n_tokens(llama_model_get_vocab(model)));
            for (size_t i = 0; i < bytes; ++i) hash = (hash ^ p[i])*1099511628211ull;
        }
        if (!r) first = hash;
        same = same && hash == first;
    }
    double sum = 0;
    for (auto & v : best) { std::sort(v.begin(), v.end()); const double x = v[v.size()/2]; printf("%.1f ", x); sum += x; }
    printf("| total %.1f hash %016llx%s\n", sum, first, same ? "" : " VARIES");
    fflush(stdout);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
