// GPU time of target checks against the number of rows, on real text, with rollback rows as in a real request.
// t_rows_check MODEL IDS_FILE CONTEXTS(comma) WIDTHS(comma) BLOCKS CHECKS TRACED
// Every check scores all its rows, then keeps min(rows,4) of them and rolls the others back.
// More than 16 rows are a short prompt piece: one scored row, all rows kept.
// Prints "WALL context width ms" on stdout. With the library of build_t_rows_trace.py stderr holds the GPU times:
// tag c<context>w<rows>u = untraced, t = every operation in its own encoder, s = untraced, all rows hold the same token.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
static std::vector<int> list(const char * s) { std::vector<int> v; std::stringstream in(s); std::string x; while (std::getline(in, x, ',')) v.push_back(atoi(x.c_str())); return v; }
int main(int argc, char ** argv) {
    if (argc < 8) return 2;
    llama_backend_init();
    llama_model_tensor_buft_override placement[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = placement;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    std::ifstream file(argv[2]);
    int n = 0, skip = 0;
    file >> n >> skip;
    std::vector<llama_token> ids(n + skip);
    for (auto & id : ids) file >> id;
    // MP_ROWS_SKIP=23 leaves the chat template out: inside a user turn this model predicts plain text badly (3.1 against 0.7 nats).
    if (const char * e = getenv("MP_ROWS_SKIP")) ids.erase(ids.begin(), ids.begin() + atoi(e));
    const auto contexts = list(argv[3]), widths = list(argv[4]);
    const int blocks = atoi(argv[5]), checks = atoi(argv[6]), traced = atoi(argv[7]);
    const int most = *std::max_element(widths.begin(), widths.end());
    auto cp = llama_context_default_params();
    cp.n_ctx = n + skip + 64;
    cp.n_batch = 4096;
    cp.n_ubatch = 2048;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.n_rs_seq = std::max(7, std::min(most, 16) - 1);
    if (const char * back = getenv("MP_ROWS_BACK")) cp.n_rs_seq = atoi(back);
    cp.n_outputs_max = cp.n_outputs_max_per_seq = std::max(8, std::min(most, 16));
    cp.kv_unified = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    auto * mem = llama_get_memory(ctx);
    auto batch = llama_batch_init(most, 0, 1);
    int at = 0;
    const bool all = getenv("MP_ROWS_ALL") != nullptr;   // keep every row: no rollback at all
    const bool scores = getenv("MP_ROWS_SCORES") != nullptr;
    unsigned long long hash = 1469598103934665603ull;
    const size_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> ref(vocab);
    const char * kl_name = getenv("MP_ROWS_KL");
    FILE * kl = kl_name ? fopen(kl_name, "rb") : nullptr;
    const bool kl_read = kl;
    if (kl_name && !kl) kl = fopen(kl_name, "wb");
    auto check = [&](int context, int w, const char * mode, const char * kind) {
        if (at + w > int(ids.size())) return true;
        char tag[64];
        snprintf(tag, sizeof tag, "c%dw%d%s", context, w, kind);
        const bool piece = w > 16;   // a short prompt piece: only its last row is scored, nothing is rolled back
        batch.n_tokens = w;
        for (int i = 0; i < w; ++i) { batch.token[i] = ids[kind[0] == 's' ? at : at + i]; batch.pos[i] = at + i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = !piece || i == w - 1; }
        llama_synchronize(ctx);
        setenv("MP_ROWS_TAG", tag, 1);
        setenv("MP_ROWS", mode, 1);
        const auto t = std::chrono::steady_clock::now();
        if (llama_decode(ctx, batch)) return false;
        llama_synchronize(ctx);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        setenv("MP_ROWS", "0", 1);
        const auto * p = (const unsigned *) llama_get_logits_ith(ctx, w - 1);
        for (size_t j = 0; j < vocab; j += 16) hash = (hash ^ p[j])*1099511628211ull;
        printf("WALL %s %.4f\n", tag, ms);
        // MP_ROWS_KL=FILE: the first build writes all its scores there, the next ones print how far theirs are from them.
        if (kl && kind[0] == 'u' && at + w < int(ids.size())) {
            printf("KL %s %d", tag, at);
            for (int i = piece ? w - 1 : 0; i < w; ++i) {
                const float * v = llama_get_logits_ith(ctx, i);
                if (!kl_read) { fwrite(v, 4, vocab, kl); ref.assign(v, v + vocab); }
                else if (fread(ref.data(), 4, vocab, kl) != vocab) return false;
                const float a = *std::max_element(ref.begin(), ref.end()), b = *std::max_element(v, v + vocab);
                double x = 0, y = 0, sum = 0;
                for (size_t j = 0; j < vocab; ++j) { x += std::exp(double(ref[j]) - a); y += std::exp(double(v[j]) - b); }
                x = std::log(x) + a; y = std::log(y) + b;
                for (size_t j = 0; j < vocab; ++j) if (ref[j] > a - 30) sum += std::exp(ref[j] - x)*((ref[j] - x) - (v[j] - y));
                const auto next = ids[at + i + 1];
                printf(" %.6f,%d,%.4f,%.4f", sum, ref[std::max_element(v, v + vocab) - v] == a, x - ref[next], y - v[next]);
            }
            printf("\n");
        }
        // MP_ROWS_RAW=1: text token, best token and loss of every row, to see whether the state is sound.
        if (getenv("MP_ROWS_RAW")) for (int i = piece ? w - 1 : 0; i < w && at + i + 1 < int(ids.size()); ++i) {
            const float * v = llama_get_logits_ith(ctx, i);
            const size_t best = std::max_element(v, v + vocab) - v; double sum = 0;
            for (size_t j = 0; j < vocab; ++j) sum += std::exp(double(v[j]) - v[best]);
            printf("RAW %s %d %d %d %zu %.4f\n", tag, at + i, ids[at + i], ids[at + i + 1], best, std::log(sum) + v[best] - v[ids[at + i + 1]]);
        }
        // MP_ROWS_SCORES=1: what every row predicts, to compare builds. Row i is scored on the text's next token.
        if (scores && !piece && kind[0] != 's') {
            printf("SCORE %s %d", tag, at);
            for (int i = 0; i < w && at + i + 1 < int(ids.size()); ++i) {
                const float * v = llama_get_logits_ith(ctx, i);
                unsigned long long h = 1469598103934665603ull;
                size_t best = 0; bool bad = false; double sum = 0;
                for (size_t j = 0; j < vocab; ++j) { h = (h ^ ((const unsigned *) v)[j])*1099511628211ull; bad |= !std::isfinite(v[j]); if (v[j] > v[best]) best = j; }
                for (size_t j = 0; j < vocab; ++j) sum += std::exp(double(v[j]) - v[best]);
                printf(" %zu,%.4f,%016llx%s", best, std::log(sum) + v[best] - v[ids[at + i + 1]], h, bad ? ",BAD" : "");
            }
            printf("\n");
        }
        const int keep = piece || all ? w : std::min(w, 4);
        at += keep;
        return w == keep || llama_memory_seq_rm(mem, 0, at, -1);
    };
    for (int c : contexts) {
        while (at < c) {
            const int k = std::min(2048, c - at);
            if (llama_decode(ctx, llama_batch_get_one(ids.data() + at, k))) return 1;
            at += k;
        }
        for (int b = 0; b < blocks; ++b) for (size_t i = 0; i < widths.size(); ++i) {
            const int w = widths[(i*(b % 2 ? widths.size() - 1 : 1) + b) % widths.size()];
            // The first check of a width builds a new graph and, once, its pipelines.
            for (int k = 0; k <= checks; ++k) if (!check(c, w, "1", k ? "u" : "f")) return 3;
        }
        for (int b = 0; b < traced; ++b) for (int w : widths) {
            if (!check(c, w, "1", "f") || !check(c, w, "2", "t")) return 3;
        }
        // Only the start-up tables of other engines repeat one token. It reads few experts, real text does not.
        if (!kl) for (int w : widths) if (w <= 16) for (int k = 0; k <= checks; ++k) if (!check(c, w, "1", k ? "s" : "f")) return 3;
    }
    printf("HASH %016llx at %d of %zu\n", hash, at, ids.size());
    if (kl) fclose(kl);
    fflush(stdout);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
