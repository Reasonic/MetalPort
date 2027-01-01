// Stock llama.cpp's log probabilities for pieces of a text, for t_muse_nll.mm. muse_nll MODEL TEXT TOKENS PIECES OUT
// Each piece is a prompt of its own behind the start token. Counted is every second token from a quarter of it on.
// OUT: TOKENS, PIECES, places per piece as int32, then for each piece its tokens (int32) and for each place the next token's log probability (FP32) and the best token (int32).
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int c, char ** v) {
    if (c != 6) return 2;
    const int n = atoi(v[3]), pieces = atoi(v[4]);
    if (n < 64 || n > 4096 || pieces < 1) return 2;
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto * m = llama_model_load_from_file(v[1], mp);
    if (!m) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = 4096; cp.swa_full = false; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * x = llama_init_from_model(m, cp);
    if (!x) return 1;
    const auto * words = llama_model_get_vocab(m);
    const int all = llama_vocab_n_tokens(words);
    std::ifstream f(v[2]);
    std::stringstream s;
    s << f.rdbuf();
    const std::string text = s.str();
    std::vector<llama_token> ids(text.size() + 8);
    const int got = llama_tokenize(words, text.c_str(), int(text.size()), ids.data(), int(ids.size()), false, false);
    if (got < pieces*(n - 1)) { printf("the text has only %d tokens\n", got); return 1; }
    std::vector<int> at;
    for (int i = n/4; i < n - 1; i += 2) at.push_back(i);
    FILE * o = fopen(v[5], "wb");
    if (!o) return 1;
    const int head[3] = {n, pieces, int(at.size())};
    fwrite(head, 4, 3, o);
    llama_batch b = llama_batch_init(n, 0, 1);
    double total = 0;
    for (int p = 0; p < pieces; ++p) {
        std::vector<llama_token> one{llama_vocab_bos(words)};
        one.insert(one.end(), ids.begin() + size_t(p)*size_t(n - 1), ids.begin() + size_t(p + 1)*size_t(n - 1));
        llama_memory_clear(llama_get_memory(x), true);
        b.n_tokens = n;
        for (int i = 0; i < n; ++i) { b.token[i] = one[size_t(i)]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i >= n/4 && i < n - 1 && (i - n/4)%2 == 0; }
        if (llama_decode(x, b)) { printf("decoding failed\n"); return 1; }
        fwrite(one.data(), 4, one.size(), o);
        for (int i : at) {
            const float * l = llama_get_logits_ith(x, i);
            const auto best = int(std::max_element(l, l + all) - l);
            double sum = 0;
            for (int j = 0; j < all; ++j) sum += std::exp(double(l[j]) - l[best]);
            const float y = float(double(l[one[size_t(i + 1)]]) - l[best] - std::log(sum));
            fwrite(&y, 4, 1, o); fwrite(&best, 4, 1, o);
            total += y;
        }
    }
    const bool bad = ferror(o) || fclose(o);
    printf("%s %d pieces of %d tokens, perplexity %.4f\n", bad ? "could not write" : "wrote", pieces, n, std::exp(-total/double(at.size())/pieces));
    llama_batch_free(b); llama_free(x); llama_model_free(m); llama_backend_free();
    return bad;
}
