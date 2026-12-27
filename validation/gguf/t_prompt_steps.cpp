// Time draft checks of a few tokens after a long prompt, and hash every score. Rollback cache as in a real request.
// t_prompt_steps MODEL IDS_FILE STEPS WIDTH...   Prints the median step per width in ms and one hash per width.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <time.h>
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
    cp.n_batch = cp.n_ubatch = 2048;
    cp.n_rs_seq = 7;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    int at = 0;
    for (; at + 2048 <= n - 2048; at += 2048) if (llama_decode(ctx, llama_batch_get_one(ids.data() + at, 2048))) return 1;
    const size_t bytes = 4*size_t(llama_vocab_n_tokens(llama_model_get_vocab(model)));
    auto batch = llama_batch_init(8, 0, 1);
    for (int a = 4; a < argc; ++a) {
        const int width = atoi(argv[a]), steps = atoi(argv[3]);
        std::vector<double> times;
        unsigned long long hash = 1469598103934665603ull;
        for (int s = -8; s < steps && at + width <= n; ++s, at += width) {
            batch.n_tokens = width;
            for (int i = 0; i < width; ++i) { batch.token[i] = ids[at + i]; batch.pos[i] = at + i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = 1; }
            llama_synchronize(ctx);
            const auto t = std::chrono::steady_clock::now();
            const double began = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;
            if (llama_decode(ctx, batch)) return 1;
            const double sent = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;
            llama_synchronize(ctx);
            if (getenv("MP_LINE")) fprintf(stderr, "MPSTEP %d %.7f %.7f %.7f\n", width, began, sent, clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9);
            if (s >= 0) times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
            for (int i = 0; i < width; ++i) {
                const auto * p = (const unsigned long long *)llama_get_logits_ith(ctx, i);
                for (size_t j = 0; j < bytes/8; ++j) hash = (hash ^ p[j])*1099511628211ull;
            }
        }
        std::sort(times.begin(), times.end());
        printf("width %d %.3f ms hash %016llx  ", width, times.empty() ? 0 : times[times.size()/2], hash);
    }
    printf("\n");
    fflush(stdout);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
