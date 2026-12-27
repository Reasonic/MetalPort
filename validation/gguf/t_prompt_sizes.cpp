// Time whole short prompts: t_prompt_sizes MODEL IDS_FILE REPEATS SIZE...
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 3) return 2;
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
    cp.n_batch = cp.n_ubatch = 2048;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_rs_seq = std::getenv("MP_ROWS") ? atoi(std::getenv("MP_ROWS")) : 7;   // draft depth
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    // Whole prompts of a few sizes. call: until llama_decode returns (graph work of the CPU and early commands), total: until the GPU is done.
    const int repeats = atoi(argv[3]);
    if (repeats == 0) {   // the first work of a fresh process: prompt, then four steps of 4 tokens, then the prompt again
        const int size = atoi(argv[4]);
        const auto run = [&](const llama_token * p, int count) {
            const auto t = std::chrono::steady_clock::now();
            if (llama_decode(ctx, llama_batch_get_one(const_cast<llama_token *>(p), count))) std::abort();
            llama_synchronize(ctx);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        };
        const double cold = run(ids.data(), size);
        double steps[4];
        for (int i = 0; i < 4; ++i) steps[i] = run(ids.data() + size + 4*i, 4);
        llama_memory_clear(llama_get_memory(ctx), true);
        const double warm = run(ids.data(), size);
        printf("first prompt %.1f steps %.1f %.1f %.1f %.1f second prompt %.1f\n", cold, steps[0], steps[1], steps[2], steps[3], warm);
        fflush(stdout);
        return 0;
    }
    for (int a = 4; a < argc; ++a) {
        const int size = std::min(atoi(argv[a]), 2048);
        std::vector<double> call, total;
        unsigned long long first = 0;
        bool same = true;
        double cold = 0;
        for (int r = 0; r <= repeats; ++r) {
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_synchronize(ctx);
            // a small step in between, so that the graph of this size is built anew, as in a real request
            if (llama_decode(ctx, llama_batch_get_one(ids.data(), 1))) return 1;
            llama_synchronize(ctx);
            llama_memory_clear(llama_get_memory(ctx), true);
            const auto t = std::chrono::steady_clock::now();
            if (llama_decode(ctx, llama_batch_get_one(ids.data(), size))) return 1;
            const auto u = std::chrono::steady_clock::now();
            llama_synchronize(ctx);
            const auto v = std::chrono::steady_clock::now();
            const double x = std::chrono::duration<double, std::milli>(u - t).count(), y = std::chrono::duration<double, std::milli>(v - t).count();
            if (r) call.push_back(x), total.push_back(y); else cold = y;
            unsigned long long hash = 1469598103934665603ull;
            const auto * p = (const unsigned char *)llama_get_logits_ith(ctx, -1);
            const size_t bytes = 4*size_t(llama_vocab_n_tokens(llama_model_get_vocab(model)));
            for (size_t i = 0; i < bytes; ++i) hash = (hash ^ p[i])*1099511628211ull;
            if (!r) first = hash;
            same = same && hash == first;
        }
        std::sort(call.begin(), call.end());
        std::sort(total.begin(), total.end());
        printf("%d tokens: first %.1f call %.1f total %.1f (%.1f-%.1f) %016llx%s | ", size, cold, call[call.size()/2], total[total.size()/2], total.front(), total.back(), first, same ? "" : " VARIES");
    }
    printf("\n");
    fflush(stdout);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
