// Is the state right after a check of up to 16 rows was rolled back by 0 to 15 of them?
// t_rows_back MODEL IDS_FILE CONTEXTS(comma) CYCLES [SKIP]    SKIP: tokens left out at the start (the chat template)
// Every cycle keeps k rows, k runs through 1..WIDTH. Arms on the same text, each from a cleared memory:
//   plain    decodes only the k rows. Nothing is ever rolled back. No rollback memory is used.
//   real     decodes WIDTH rows of the text and rolls back WIDTH - k.
//   junk     the same, but the rows to be rolled back hold other tokens. The kept rows must have the SAME BITS as in "real".
// plain and real use other numbers of rows, so other kernels: their scores may differ by rounding only (KL as between batch sizes).
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 5) return 2;
    llama_backend_init();
    llama_model_tensor_buft_override placement[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = placement;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    std::ifstream file(argv[2]);
    int n = 0, extra = 0;
    file >> n >> extra;
    std::vector<llama_token> ids(n + extra);
    for (auto & id : ids) file >> id;
    const int cycles = atoi(argv[4]), skip = argc > 5 ? atoi(argv[5]) : 23;
    const size_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<int> contexts; std::stringstream in(argv[3]);
    for (std::string x; std::getline(in, x, ',');) contexts.push_back(atoi(x.c_str()));
    // One arm. Returns the scores of all kept rows, in text order.
    auto run = [&](int context, int width, int back, char arm, int start, std::vector<float> & out) {
        auto cp = llama_context_default_params();
        cp.n_ctx = context + 16*cycles + 64;
        cp.n_batch = 4096; cp.n_ubatch = 2048;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.n_rs_seq = back;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 16;
        cp.kv_unified = false;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        auto * ctx = llama_init_from_model(model, cp);
        if (!ctx) return false;
        auto batch = llama_batch_init(16, 0, 1);
        const auto * text = ids.data() + start;
        bool ok = true;
        out.clear();
        for (int at = 0; at < context && ok;) { const int k = std::min(2048, context - at); ok = !llama_decode(ctx, llama_batch_get_one(const_cast<llama_token *>(text) + at, k)); at += k; }
        for (int c = 0, at = context; c < cycles && ok; ++c) {
            const int keep = 1 + (c*7)%width, rows = arm == 'p' ? keep : width;
            batch.n_tokens = rows;
            for (int i = 0; i < rows; ++i) { batch.token[i] = arm == 'j' && i >= keep ? 1000 + 37*i + 11*c : text[at + i]; batch.pos[i] = at + i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = 1; }
            ok = !llama_decode(ctx, batch);
            llama_synchronize(ctx);
            for (int i = 0; i < keep && ok; ++i) { const float * v = llama_get_logits_ith(ctx, i); out.insert(out.end(), v, v + vocab); }
            at += keep;
            if (ok && rows > keep) ok = llama_memory_seq_rm(llama_get_memory(ctx), 0, at, -1);
        }
        llama_batch_free(batch);
        llama_free(ctx);
        return ok;
    };
    auto loss = [&](const float * v, llama_token next) {
        const float best = *std::max_element(v, v + vocab); double sum = 0;
        for (size_t j = 0; j < vocab; ++j) sum += std::exp(double(v[j]) - best);
        return std::log(sum) + best - v[next];
    };
    auto report = [&](const char * name, int context, int start, const std::vector<float> & a, const std::vector<float> * ref, bool bits) {
        const size_t count = a.size()/vocab;
        double total = 0, far = 0, most = 0; int same = 0, equal = 0; std::vector<double> all;
        unsigned long long hash = 1469598103934665603ull;
        for (size_t r = 0; r < count; ++r) {
            const float * v = a.data() + r*vocab;
            for (size_t j = 0; j < vocab; ++j) hash = (hash ^ ((const unsigned *) v)[j])*1099511628211ull;
            total += loss(v, ids[start + context + r + 1]);
            if (!ref) continue;
            const float * w = ref->data() + r*vocab;
            equal += !memcmp(v, w, 4*vocab);
            same += std::max_element(v, v + vocab) - v == std::max_element(w, w + vocab) - w;
            const float x = *std::max_element(w, w + vocab), y = *std::max_element(v, v + vocab);
            double p = 0, q = 0, sum = 0;
            for (size_t j = 0; j < vocab; ++j) { p += std::exp(double(w[j]) - x); q += std::exp(double(v[j]) - y); }
            p = std::log(p) + x; q = std::log(q) + y;
            for (size_t j = 0; j < vocab; ++j) if (w[j] > x - 30) sum += std::exp(w[j] - p)*((w[j] - p) - (v[j] - q));
            all.push_back(sum); far += sum; most = std::max(most, sum);
        }
        std::sort(all.begin(), all.end());
        printf("BACK context %d %s: %zu rows, mean loss %.4f, hash %016llx", context, name, count, total/count, hash);
        if (ref) printf(", bits equal %d, same top %d, KL mean %.5f median %.5f largest %.4f%s", equal, same, far/count, all[count/2], most, bits ? (equal == int(count) ? " BITS OK" : " BITS DIFFER") : "");
        printf("\n"); fflush(stdout);
    };
    std::vector<float> plain, real, junk;
    if (!run(contexts[0], 8, 0, 'p', 0, plain)) return 3;
    report("plain, with the chat template", contexts[0], 0, plain, nullptr, false);
    for (int c : contexts) for (int width : {8, 16}) {
        char name[64];
        if (!run(c, width, 0, 'p', skip, plain)) return 3;
        snprintf(name, sizeof name, "plain, chunks of 1 to %d", width); report(name, c, skip, plain, nullptr, false);
        if (!run(c, width, width - 1, 'r', skip, real)) return 3;
        snprintf(name, sizeof name, "real, %d rows, rollback memory %d", width, width - 1); report(name, c, skip, real, &plain, false);
        if (!run(c, width, width - 1, 'j', skip, junk)) return 3;
        snprintf(name, sizeof name, "junk against real, %d rows", width); report(name, c, skip, junk, &real, true);
    }
    llama_model_free(model);
    llama_backend_free();
}
