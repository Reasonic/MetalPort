// Time each 2,048-token prompt chunk of a build. chunk_time MODEL IDS_FILE [REPEATS]
// Prints the best of REPEATS per chunk, in ms. No MTP, so this is prompt work only.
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
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    std::vector<double> best(n/2048, 1e9);
    const int repeats = argc > 3 ? atoi(argv[3]) : 2;
    for (int r = 0; r <= repeats; ++r) { // the first pass warms up pipelines
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t c = 0; c < best.size(); ++c) {
            llama_synchronize(ctx);
            auto t = std::chrono::steady_clock::now();
            if (llama_decode(ctx, llama_batch_get_one(ids.data() + 2048*c, 2048))) return 1;
            llama_synchronize(ctx);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            if (r) best[c] = std::min(best[c], ms);
        }
    }
    double sum = 0;
    for (double x : best) { printf("%.1f ", x); sum += x; }
    printf("| total %.1f\n", sum);
    fflush(stdout);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
