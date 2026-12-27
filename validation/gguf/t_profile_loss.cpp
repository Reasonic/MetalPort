// Next-token loss at every STEP-th position of one long prompt. t_profile_loss MODEL IDS_FILE STEP PIECE
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
int main(int argc, char ** argv) {
    if (argc != 5) return 2;
    const int step = atoi(argv[3]), piece = atoi(argv[4]);
    std::ifstream in(argv[2]); int n = 0, skip = 0; in >> n >> skip;
    std::vector<llama_token> ids(n); for (auto & id : ids) in >> id;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model || !in) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = n + 64; cp.n_batch = cp.n_ubatch = piece; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.n_rs_seq = 7;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto batch = llama_batch_init(piece, 0, 1);
    for (int at = 0; at < n; at += piece) {
        batch.n_tokens = std::min(piece, n - at);
        for (int i = 0; i < batch.n_tokens; ++i) {
            batch.token[i] = ids[at + i]; batch.pos[i] = at + i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0;
            batch.logits[i] = i == batch.n_tokens - 1 || (at + i)%step == step - 1;
        }
        if (llama_decode(ctx, batch)) return 1;
        for (int i = 0; i < batch.n_tokens; ++i) {
            const int p = at + i;
            if (p%step != step - 1 || p + 1 >= n) continue;
            const float * x = llama_get_logits_ith(ctx, i);
            const float top = *std::max_element(x, x + vocab); double s = 0;
            for (int j = 0; j < vocab; ++j) s += std::exp(x[j] - top);
            printf("LOSS %d %.6f\n", p, top + std::log(s) - x[ids[p + 1]]);
        }
    }
    llama_batch_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
