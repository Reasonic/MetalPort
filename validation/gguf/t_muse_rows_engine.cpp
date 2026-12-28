// Time and score hash of draft checks with 1 to 16 rows, with the whole model. Needs the GPU.
// usage: t_muse_rows_engine MODEL.gguf ROWS,ROWS... [REPEATS]
// Each check decodes ROWS tokens after the same 64-token prompt and asks for the scores of all of them.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    const int repeats = argc > 3 ? atoi(argv[3]) : 5, start = 64;
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr); }, nullptr);
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = cp.n_ubatch = 64; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int words = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::mt19937 rng(5);
    std::vector<llama_token> ids(start + 16);
    for (auto & t : ids) t = 1000 + rng()%100000;
    llama_batch batch = llama_batch_init(64, 0, 1);
    auto run = [&](int from, int count, bool scores) {
        batch.n_tokens = count;
        for (int i = 0; i < count; ++i) { batch.token[i] = ids[from + i]; batch.pos[i] = from + i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = scores; }
        if (llama_decode(ctx, batch)) { puts("decode failed"); exit(1); }
        llama_synchronize(ctx);
    };
    run(0, start, false);
    std::stringstream list(argv[2]);
    for (std::string s; std::getline(list, s, ',');) {
        const int rows = std::clamp(atoi(s.c_str()), 1, 16);
        std::vector<double> ms;
        uint64_t hash = 0;
        for (int i = 0; i <= repeats; ++i) {        // the first one builds the graph and the pipelines
            // Recurrent layers cannot go back, so such a model reads the start again.
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, start, -1)) { llama_memory_clear(llama_get_memory(ctx), true); run(0, start, false); }
            const auto t = std::chrono::steady_clock::now();
            run(start, rows, true);
            if (i) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
            uint64_t h = 1469598103934665603ull;
            for (int r = 0; r < rows; ++r) {
                const auto * p = (const uint32_t *) llama_get_logits_ith(ctx, r);
                for (int w = 0; w < words; ++w) h = (h ^ p[w])*1099511628211ull;
            }
            if (i && h != hash) puts("scores change between repeats");
            hash = h;
        }
        std::sort(ms.begin(), ms.end());
        printf("rows %2d  %7.1f ms (%.1f to %.1f)  scores %016llx\n", rows, ms[ms.size()/2], ms.front(), ms.back(), (unsigned long long) hash);
        fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
}
