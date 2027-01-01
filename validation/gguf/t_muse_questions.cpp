// Judges short answers about long texts with llama.cpp's own interface, for t_muse_questions.py.
// A text is read once. All its questions follow in one batch, each as a sequence of its own that shares the text, so a build
// that rounds large prompt batches rounds the text, the questions and the answers. An answer is right if every one of its
// tokens, and the line break behind it, is the model's first choice. That is what writing it word by word would give.
// usage: t_muse_questions MODEL CASES tokens|shared|alone|restored [GPU layers]
//   tokens  reads the vocabulary only and prints how many tokens everything has
//   alone   reads the whole text again for each question: slow, to check shared
//   restored  reads a text once and goes back to its end for each question, one after the other: for models with a recurrent state
// CASES holds for each text a line "text BYTES" and the text, then for each question "ask BYTES BYTES", the question and the answer.
// Output: one line for each question: text, question, answer tokens, right, log probability of the answer, its lowest margin
// (score of the right token minus the best other one), digest of the scores, first choice at the first wrong token in hex.
#include "llama.h"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
typedef std::vector<llama_token> Ids;
static void need(bool ok, const char * why) { if (!ok) { std::fprintf(stderr, "error: %s\n", why); std::exit(1); } }
struct Ask { Ids ids; int answer; };      // the last ids are the answer
struct Text { Ids ids; std::vector<Ask> asks; };

int main(int argc, char ** argv) {
    need(argc >= 4, "usage: t_muse_questions MODEL CASES tokens|shared|alone|restored [GPU layers]");
    const std::string how = argv[3];
    need(how == "tokens" || how == "shared" || how == "alone" || how == "restored", "unknown way");
    llama_log_set([](ggml_log_level level, const char * s, void *) { if (level == GGML_LOG_LEVEL_ERROR) std::fputs(s, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = how == "tokens";
    mp.n_gpu_layers = argc > 4 ? std::atoi(argv[4]) : 99;
    if (mp.vocab_only) mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    need(model, "cannot load the model");
    const auto * vocab = llama_model_get_vocab(model);
    auto tokens = [&](const std::string & s, bool first) {
        Ids out(s.size() + 8);
        const int n = llama_tokenize(vocab, s.data(), int(s.size()), out.data(), int(out.size()), first, false);
        need(n > 0, "cannot split a text into tokens");
        out.resize(n);
        return out;
    };

    std::vector<Text> texts;
    std::ifstream in(argv[2], std::ios::binary);
    need(bool(in), "cannot read the cases");
    auto take = [&](size_t n) { std::string s(n, 0); in.read(s.data(), std::streamsize(n)); need(size_t(in.gcount()) == n, "the cases end early"); return s; };
    size_t longest = 0, widest = 0, most = 0;
    for (std::string line; std::getline(in, line);) {
        size_t a = 0, b = 0;
        if (std::sscanf(line.c_str(), "text %zu", &a) == 1) texts.push_back({tokens(take(a), true), {}});
        else {
            need(std::sscanf(line.c_str(), "ask %zu %zu", &a, &b) == 2 && !texts.empty(), "bad line in the cases");
            const std::string question = take(a), answer = take(b);
            const Ids head = tokens(question, false);
            Ids all = tokens(question + answer, false);
            // The answer must begin at a token of its own, or the model would have to answer something else.
            need(all.size() > head.size() && std::equal(head.begin(), head.end(), all.begin()), "an answer changes the tokens of its question");
            const int n = int(all.size() - head.size());
            texts.back().asks.push_back({std::move(all), n});
        }
        in.get();       // the line break behind the piece
    }
    for (const auto & t : texts) {
        size_t sum = 0;
        for (const auto & q : t.asks) sum += q.ids.size();
        longest = std::max(longest, t.ids.size()); widest = std::max(widest, sum); most = std::max(most, t.asks.size());
        if (how == "tokens") {
            std::printf("text %zu tokens %zu, questions %zu with %zu tokens, answers", size_t(&t - texts.data()), t.ids.size(), t.asks.size(), sum);
            for (const auto & q : t.asks) std::printf(" %d", q.answer);
            std::puts("");
        }
    }
    if (how == "tokens") return 0;

    auto cp = llama_context_default_params();
    cp.n_ctx = uint32_t((longest + widest + 255)/256*256);
    cp.n_batch = uint32_t(std::max<size_t>(longest + widest, 2048));
    cp.n_ubatch = std::getenv("MP_SHARE") ? 4096 : 2048;       // as the engine reads Muse with and without the Neural Engine
    cp.n_seq_max = how == "restored" ? 1 : uint32_t(most + 1);
    cp.kv_unified = true;
    cp.swa_full = true;      // the questions branch off behind the text, also in layers with a sliding window
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, cp);
    need(ctx, "cannot make a context");
    auto * memory = llama_get_memory(ctx);
    const int words = llama_vocab_n_tokens(vocab);
    auto batch = llama_batch_init(int(cp.n_batch), 0, 1);
    auto add = [&](llama_token id, int pos, int seq, bool out) {
        const int i = batch.n_tokens++;
        batch.token[i] = id; batch.pos[i] = pos; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = seq; batch.logits[i] = out;
    };
    for (size_t t = 0; t < texts.size(); ++t) {
        const auto & text = texts[t];
        const int n = int(text.ids.size());
        std::vector<int> at(text.asks.size());      // where the row before the answer lies in the batch
        auto put = [&](size_t q, int seq) {
            const auto & ask = text.asks[q];
            const int size = int(ask.ids.size());
            for (int i = 0; i < size; ++i) {
                if (i == size - ask.answer - 1) at[q] = batch.n_tokens;
                add(ask.ids[i], n + i, seq, i >= size - ask.answer - 1 && i < size - 1);
            }
        };
        auto judge = [&](size_t q) {
            const auto & ask = text.asks[q];
            double sum = 0, margin = INFINITY;
            uint64_t digest = 1469598103934665603ull;
            llama_token wrong = -1;
            for (int i = 0; i < ask.answer; ++i) {
                const float * s = llama_get_logits_ith(ctx, at[q] + i);
                need(s, "no scores");
                const llama_token right = ask.ids[ask.ids.size() - ask.answer + i];
                int other = right == 0 ? 1 : 0;
                float top = s[0];
                for (int w = 0; w < words; ++w) {
                    top = std::max(top, s[w]);
                    if (w != right && s[w] > s[other]) other = w;
                    uint32_t bits;
                    std::memcpy(&bits, s + w, 4);
                    digest = (digest ^ bits)*1099511628211ull;
                }
                need(std::isfinite(top), "a score is not a number");
                double total = 0;
                for (int w = 0; w < words; ++w) total += std::exp(double(s[w]) - top);
                sum += s[right] - top - std::log(total);
                margin = std::min(margin, double(s[right]) - s[other]);
                if (wrong < 0 && s[right] <= s[other]) wrong = other;
            }
            std::printf("%zu %zu %d %d %.6f %.6f %016llx ", t, q, ask.answer, int(wrong < 0), sum, margin, (unsigned long long) digest);
            char piece[64];
            const int k = wrong >= 0 ? llama_token_to_piece(vocab, wrong, piece, sizeof(piece), 0, true) : 0;
            for (int i = 0; i < k; ++i) std::printf("%02x", uint8_t(piece[i]));
            std::puts(wrong < 0 ? "-" : "");
        };
        if (how == "alone") {
            for (size_t q = 0; q < text.asks.size(); ++q) {
                llama_memory_clear(memory, false);
                batch.n_tokens = 0;
                for (int i = 0; i < n; ++i) add(text.ids[i], i, 0, false);
                put(q, 0);
                need(llama_decode(ctx, batch) == 0, "the model stopped");
                judge(q);
            }
        } else if (how == "restored") {
            llama_memory_clear(memory, true);
            batch.n_tokens = 0;
            for (int i = 0; i < n; ++i) add(text.ids[i], i, 0, false);
            need(llama_decode(ctx, batch) == 0, "the model stopped in a text");
            std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
            need(llama_state_seq_get_data(ctx, state.data(), state.size(), 0) == state.size(), "cannot keep the state");
            for (size_t q = 0; q < text.asks.size(); ++q) {
                if (q) {
                    llama_memory_clear(memory, true);
                    need(llama_state_seq_set_data(ctx, state.data(), state.size(), 0) > 0, "cannot go back to the end of the text");
                }
                batch.n_tokens = 0;
                put(q, 0);
                need(llama_decode(ctx, batch) == 0, "the model stopped in a question");
                judge(q);
            }
        } else {
            llama_memory_clear(memory, false);
            batch.n_tokens = 0;
            for (int i = 0; i < n; ++i) add(text.ids[i], i, 0, false);
            need(llama_decode(ctx, batch) == 0, "the model stopped in a text");
            batch.n_tokens = 0;
            for (size_t q = 0; q < text.asks.size(); ++q) {
                llama_memory_seq_cp(memory, 0, int(q) + 1, -1, -1);
                put(q, int(q) + 1);
            }
            need(llama_decode(ctx, batch) == 0, "the model stopped in the questions");
            for (size_t q = 0; q < text.asks.size(); ++q) judge(q);
        }
        std::fflush(stdout);
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
}
