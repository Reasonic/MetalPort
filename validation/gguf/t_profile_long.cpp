// Scores deep inside one long prompt, against a saved run: KL, next-token loss and best token, by depth.
// t_profile_long MODEL IDS_FILE save|compare FILE STEP PIECE...   (every STEP-th position is scored, the last piece size repeats)
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 7) return 2;
    const bool save = !strcmp(argv[3], "save");
    const int step = atoi(argv[5]);
    FILE * file = fopen(argv[4], save ? "wb" : "rb");
    std::ifstream in(argv[2]); int n = 0, skip = 0; in >> n >> skip;
    std::vector<llama_token> ids(n); for (auto & id : ids) in >> id;
    std::vector<int> pieces; int most = 0;
    for (int at = 0, i = 6; at < n; i += i + 1 < argc) { pieces.push_back(std::min(atoi(argv[i]), n - at)); at += pieces.back(); most = std::max(most, pieces.back()); }
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model || !file || !in) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = n + 64; cp.n_batch = cp.n_ubatch = most; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.n_rs_seq = 7;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    struct Row { int at; double kl, base, loss; bool same; };
    std::vector<Row> rows; std::vector<float> ref(vocab); size_t odd = 0;
    auto batch = llama_batch_init(most, 0, 1);
    int at = 0;
    for (int size : pieces) {
        batch.n_tokens = size;
        for (int i = 0; i < size; ++i) {
            batch.token[i] = ids[at + i]; batch.pos[i] = at + i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0;
            batch.logits[i] = i == size - 1 || (at + i)%step == step - 1;
        }
        if (llama_decode(ctx, batch)) { printf("piece failed\n"); return 1; }
        for (int i = 0; i < size; ++i) {
            const int p = at + i;
            if (p%step != step - 1 || p + 1 >= n) continue;
            const float * got = llama_get_logits_ith(ctx, i);
            if (save) { if (fwrite(got, 4, vocab, file) != size_t(vocab)) return 1; continue; }
            if (fread(ref.data(), 4, vocab, file) != size_t(vocab)) return 1;
            auto sum = [&](const float * x, int & top) { top = int(std::max_element(x, x + vocab) - x); double s = 0; for (int j = 0; j < vocab; ++j) s += std::exp(x[j] - x[top]); return x[top] + std::log(s); };
            int ta, tb; const double a = sum(ref.data(), ta), b = sum(got, tb); double kl = 0;
            for (int j = 0; j < vocab; ++j) { odd += !std::isfinite(got[j]); const double q = ref[j] - a; if (q > -40) kl += std::exp(q)*(q - (got[j] - b)); }
            rows.push_back({p, kl, a - ref[ids[p + 1]], b - got[ids[p + 1]], ta == tb});
        }
        at += size;
    }
    const int parts = n <= 16384 ? 4 : 8;
    for (int k = save ? parts + 1 : 0; k <= parts; ++k) {
        std::vector<double> kl; double base = 0, d = 0, dd = 0; int same = 0, over = 0;
        for (auto & r : rows) if (k == parts || r.at/((n + parts - 1)/parts) == k) {
            kl.push_back(r.kl); base += r.base; d += r.loss - r.base; dd += (r.loss - r.base)*(r.loss - r.base); same += r.same; over += r.kl > 1;
        }
        const double m = double(kl.size()); if (m < 2) continue;
        double total = 0, sq = 0; for (double x : kl) { total += x; sq += x*x; }
        std::sort(kl.begin(), kl.end());
        printf("  %s%d of %d: %4.0f scored, KL %.4f +- %.4f median %.5f 99%% %.3f most %.2f above 1: %d | loss %.4f change %+.4f +- %.4f | same best %.2f%%\n", k == parts ? "ALL, " : "part ", k == parts ? parts : k + 1, parts, m,
               total/m, std::sqrt(std::max(0.0, sq/m - total/m*total/m)/m), kl[kl.size()/2], kl[size_t(m*0.99)], kl.back(), over, base/m, d/m, std::sqrt(std::max(0.0, dd/m - d/m*d/m)/m), 100.0*same/m);
    }
    if (odd) printf("  NOT FINITE %zu\n", odd);
    fclose(file); llama_batch_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
