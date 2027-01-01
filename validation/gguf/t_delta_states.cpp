// t_delta_states MODEL run OUT: a fixed plan of checks, single tokens, prompts, emptied chats and restored chats. Writes all scores and the saved states to OUT.
// t_delta_states compare A B: how far are two such files apart? One run has a new kernel for the delta net switched on, the other off (MP_M2_NO).
// The states of a hybrid model are the risky part: a check leaves its rows pending, the next batch applies those that were kept. Every way out of a check has to be followed by every kind of batch.
// Within a run, whatever is done again from a restored state must give the same bits. Exit code: 0 fine, 1 a repeat differs or a best token changed, 2 cannot be tested here.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
struct Part { std::string name; uint32_t kind; std::vector<uint8_t> data; };     // kind 0: scores, rows of the vocabulary; 1: a saved state
static const char * TEXT = "The harbour was quiet when the first boats came back. Anna counted them from the wall, as her father had done, and wrote the number into a small book. "
    "def merge(a, b):\n    out = []\n    while a and b:\n        out.append(a.pop(0) if a[0] < b[0] else b.pop(0))\n    return out + a + b\n"
    "In 1926 the town had 3,412 people, two schools and one bank; twenty years later half of the houses stood empty. {\"city\": \"Lisbon\", \"people\": 545923, \"rivers\": [\"Tejo\"]} ";
static int run(const char * path, const char * out) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(path, mp); if (!model) return 2;
    auto * vocab = llama_model_get_vocab(model); const int size = llama_vocab_n_tokens(vocab), undo = 7;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 2048; cp.n_ubatch = 2048; cp.n_threads = cp.n_threads_batch = 4; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.kv_unified = false;
    cp.n_rs_seq = undo; cp.n_outputs_max = cp.n_outputs_max_per_seq = undo + 9;
    auto * ctx = llama_init_from_model(model, cp); if (!ctx) return 2;
    auto * mem = llama_get_memory(ctx);
    const bool hybrid = llama_model_is_hybrid(model) || llama_model_is_recurrent(model);
    if (hybrid && int(llama_n_rs_seq(ctx)) != undo) { printf("no rollback for this model\n"); return 2; }
    std::vector<llama_token> words(4096); { std::string t; while (t.size() < 9000) t += TEXT; const int n = llama_tokenize(vocab, t.c_str(), int(t.size()), words.data(), int(words.size()), false, false); if (n >= 1500) words.resize(n); else for (size_t i = 0; i < words.size(); ++i) words[i] = llama_token((i*7919 + i/5)%size); }     // a made-up model has no words
    std::ofstream file(out, std::ios::binary); auto * batch = llama_batch_ext_init(ctx); int pos = 0, at = 0, steps = 0, wrong = 0;
    const auto put = [&](const std::string & name, uint32_t kind, const void * p, uint64_t n) { uint32_t l = name.size(); file.write((char *) &l, 4); file.write(name.data(), l); file.write((char *) &kind, 4); file.write((char *) &n, 8); file.write((const char *) p, n); };
    // rows tokens of the text from place `from`, scores of the last `outputs` rows
    const auto step = [&](const std::string & name, int rows, int outputs, int from) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < rows; ++i) { llama_pos p = pos + i; const int k = llama_batch_ext_add_token(batch, 0, words[(from + i)%words.size()]); llama_batch_ext_set_pos(batch, k, &p); llama_batch_ext_set_output_logits(batch, k, i >= rows - outputs); }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { printf("%s: FAILED\n", name.c_str()); exit(1); }
        llama_synchronize(ctx); pos += rows; ++steps;
        std::vector<float> s; for (int i = rows - outputs; i < rows; ++i) { const float * x = llama_get_logits_ith(ctx, i); s.insert(s.end(), x, x + size); }
        if (!name.empty()) put(name, 0, s.data(), s.size()*4);
        return s;
    };
    const auto keep = [&](int rows, int kept) { if (kept < rows) { pos -= rows - kept; if (!llama_memory_seq_rm(mem, 0, pos, -1) || llama_memory_seq_pos_max(mem, 0) != pos - 1) { printf("rollback of %d of %d rows FAILED\n", rows - kept, rows); exit(1); } } };
    const auto save = [&](llama_state_seq_flags flags) { std::vector<uint8_t> b(llama_state_seq_get_size_ext(ctx, 0, flags)); if (llama_state_seq_get_data_ext(ctx, b.data(), b.size(), 0, flags) != b.size()) { printf("saving FAILED\n"); exit(1); } return b; };
    const auto load = [&](const std::vector<uint8_t> & b, int to, llama_state_seq_flags flags) { if (llama_state_seq_set_data_ext(ctx, b.data(), b.size(), 0, flags) != b.size()) { printf("restoring FAILED\n"); exit(1); } pos = to; };
    const auto clear = [&] { llama_memory_clear(mem, true); pos = 0; };
    const auto again = [&](const std::string & name, const std::vector<float> & a, const std::vector<float> & b) { if (a.size() != b.size() || memcmp(a.data(), b.data(), a.size()*4)) { ++wrong; printf("%s: another result from the same restored state\n", name.c_str()); } };
    const auto PART = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    // 1. Each number of rows with each number kept, followed in turn by another check, one token, a short and a long prompt
    step("prompt 100", 100, 1, 0); at = 100;
    for (int n = 2; n <= undo + 1; ++n) for (int k = 1; k <= n; ++k) {
        const std::string name = std::to_string(n) + " rows, " + std::to_string(k) + " kept";
        step(name, n, n, at); keep(n, k); at += k;
        const int next = (n*3 + k)%5;
        if (next == 1) { step(name + ", then 1", 1, 1, at); at += 1; }
        if (next == 2) { step(name + ", then 1 and 1", 1, 1, at); at += 1; step(name + ", then 1 and 1 again", 1, 1, at); at += 1; }
        if (next == 3) { step(name + ", then 20", 20, 1, at); at += 20; }
        if (next == 4) { step(name + ", then 70", 70, 1, at); at += 70; }
    }
    // 2. One row more than can be taken back: nothing stays pending
    step("9 rows", undo + 2, undo + 2, at); at += undo + 2; step("9 rows, then 4", 4, 4, at); keep(4, 2); at += 2;
    // 3. A chat saved with rows pending, and restored: the same batches must give the same bits, and the saved state is compared between the runs
    for (int next : {1, 3, 8, 20, 70}) {
        auto b = save(PART); const auto whole = save(0); const int from = pos; const std::string name = "saved with rows pending, then " + std::to_string(next);
        put("state before " + std::to_string(next), 1, b.data(), b.size());
        const auto x = step(name, next, std::min(next, 8), at); load(whole, from, 0); const auto y = step("", next, std::min(next, 8), at); again(name, x, y);
        at += next; step(name + ", check", 5, 5, at); keep(5, next%5 + 1); at += next%5 + 1;
    }
    // 4. MTP's way: only the states are put back, then the attention's rows are taken away
    { auto b = save(PART); const int from = pos; const auto x = step("states only, 30", 30, 1, at); load(b, from, PART); if (!llama_memory_seq_rm(mem, 0, from, -1)) { printf("trimming FAILED\n"); return 1; } const auto y = step("", 30, 1, at); again("states only", x, y); at += 30; step("states only, check", 6, 6, at); keep(6, 3); at += 3; }
    // 5. Two chats in turns. The second starts with a prompt as short as a check, in a memory that holds the first one's states
    const auto first = save(0); const int first_pos = pos, first_at = at; std::vector<float> alone;
    for (int n : {2, 5, 8}) {
        clear(); const std::string name = "emptied, prompt of " + std::to_string(n); step(name, n, n, 7*n); step(name + ", check", 4, 4, 8*n); keep(4, 2);
        const auto second = save(0); const int second_pos = pos;
        load(first, first_pos, 0); const auto x = step("first chat again after " + std::to_string(n), 7, 7, first_at); if (alone.empty()) alone = x; else again("first chat", alone, x);
        load(second, second_pos, 0); step(name + ", back in it", 3, 3, 8*n + 2);
    }
    // 6. A chat is taken back as the engine's kept chats do it: a mark at the end of its prompt, an answer of checks across a multiple of 256, a copy of the whole chat, another
    // chat of another length in between, then the copy, the mark's states and the cut. The same answer again must give the same bits, from its first check on.
    for (int n : {240, 590}) {
        const std::string name = "taken back to " + std::to_string(n);
        const auto answer = [&](const std::string & say) { std::vector<float> all; int to = 11*n; for (int r : {8, 3, 5, 2, 7, 4, 6, 1, 8, 2, 5}) { const auto x = step(say.empty() ? "" : say + ", check at " + std::to_string(pos), r, r, to); all.insert(all.end(), x.begin(), x.end()); const int k = std::max(1, r - r%3); keep(r, k); to += k; } return all; };
        clear(); step(name + ", prompt", n, 1, 5*n); const auto mark = save(PART); const auto x = answer(name); const auto whole = save(0); const int whole_pos = pos;
        clear(); step(name + ", other chat", 1000 - n, 1, 3*n); answer("");
        clear(); load(whole, whole_pos, 0); load(mark, n, PART); if (!llama_memory_seq_rm(mem, 0, n, -1) || llama_memory_seq_pos_max(mem, 0) != n - 1) { printf("taking back FAILED\n"); return 1; }
        again(name, x, answer(name + ", again"));
        clear(); load(whole, whole_pos, 0); step(name + ", on from its end", 6, 6, 13*n); keep(6, 2);
    }
    auto b = save(PART); put("state at the end", 1, b.data(), b.size());
    printf("vocabulary %d, %d batches, %d repeats differ\n", size, steps, wrong); llama_batch_ext_free(batch); llama_free(ctx); llama_model_free(model); file.close(); return file.fail() ? 1 : wrong ? 1 : 0;
}
static std::vector<Part> read(const char * path) {
    std::ifstream f(path, std::ios::binary); std::vector<Part> all; uint32_t l;
    while (f.read((char *) &l, 4)) { Part p; uint64_t n; p.name.resize(l); f.read(&p.name[0], l); f.read((char *) &p.kind, 4); f.read((char *) &n, 8); p.data.resize(n); f.read((char *) p.data.data(), n); if (!f) break; all.push_back(std::move(p)); }
    return all;
}
static int compare(const char * a, const char * b, int size) {
    const auto x = read(a), y = read(b); int best = 0, rows = 0, bits = 0; double worst = 0, kl_most = 0; std::string where, kl_where;
    if (x.empty() || x.size() != y.size()) { printf("different plans: %zu and %zu parts\n", x.size(), y.size()); return 1; }
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i].name != y[i].name || x[i].data.size() != y[i].data.size()) { printf("different parts: %s and %s\n", x[i].name.c_str(), y[i].name.c_str()); return 1; }
        const bool equal = x[i].data == y[i].data; bits += equal; const auto * p = (const float *) x[i].data.data(); const auto * q = (const float *) y[i].data.data(); const size_t n = x[i].data.size()/4;
        if (x[i].kind == 1) {       // most of it is FP32; counts and sizes are compared through the bytes that differ
            size_t other = 0; double most = 0, top = 0; for (size_t k = 0; k < n; ++k) { if (memcmp(p + k, q + k, 4)) ++other; if (std::isfinite(p[k]) && std::isfinite(q[k])) { most = std::max(most, std::fabs(double(p[k]) - q[k])); top = std::max(top, std::fabs(double(p[k]))); } }
            printf("%-24s %zu bytes, %zu of %zu numbers differ, by at most %.3g (largest value %.3g)\n", x[i].name.c_str(), x[i].data.size(), other, n, most, top); continue;
        }
        for (size_t r = 0; r + size <= n; r += size) {
            ++rows; const float * u = p + r, * v = q + r; const auto top = std::max_element(u, u + size) - u; best += top == std::max_element(v, v + size) - v;
            double su = 0, sv = 0, kl = 0; for (int k = 0; k < size; ++k) { su += std::exp(double(u[k]) - u[top]); sv += std::exp(double(v[k]) - u[top]); const double d = std::fabs(double(u[k]) - v[k]); if (!(d <= worst)) { worst = d; where = x[i].name; } }
            for (int k = 0; k < size; ++k) { const double pu = std::exp(double(u[k]) - u[top])/su; if (pu > 0) kl += pu*(double(u[k]) - v[k] - std::log(su) + std::log(sv)); }
            if (!(kl <= kl_most)) { kl_most = kl; kl_where = x[i].name; }
        }
    }
    printf("%d of %zu parts bit-equal; %d rows, the same best token in %d; largest difference %.4g (%s), largest KL %.3g (%s)\n", bits, x.size(), rows, best, worst, where.c_str(), kl_most, kl_where.c_str());
    return best == rows ? 0 : 1;
}
int main(int c, char ** v) {
    if (c == 4 && !strcmp(v[2], "run")) return run(v[1], v[3]);
    if (c == 5 && !strcmp(v[1], "compare")) return compare(v[2], v[3], atoi(v[4]));
    printf("t_delta_states MODEL run OUT | t_delta_states compare A B VOCABULARY\n"); return 2;
}
