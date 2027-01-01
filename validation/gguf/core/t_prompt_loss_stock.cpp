// t_prompt_loss_stock MODEL.gguf OUT WHO TEXT.txt ...: see prompt_loss.h. With llama.cpp, whose own sizes of pieces read the prompt. Also writes OUT/TEXT.ids. UBATCH=n: other sizes of pieces, to see how far stock moves against itself.
#include "prompt_loss.h"
#include "llama.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <fstream>
#include <iterator>
static void need(bool ok, const char * what) { if (!ok) { fprintf(stderr, "%s\n", what); exit(1); } }

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 5, "usage: t_prompt_loss_stock MODEL.gguf OUT WHO TEXT.txt ...");
    llama_backend_init();
    llama_model_tensor_buft_override cpu[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON; mp.tensor_buft_overrides = cpu;
    auto * model = llama_model_load_from_file(argv[1], mp);
    need(model, "model failed to load");
    const auto * vocab = llama_model_get_vocab(model);
    const int words = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 4096; cp.n_ubatch = prompt_loss::number("UBATCH") ? (uint32_t) prompt_loss::number("UBATCH") : 2048; cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.kv_unified = false;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = prompt_loss::ROWS_BEHIND;
    auto * ctx = llama_init_from_model(model, cp);
    need(ctx, "context failed");
    auto * batch = llama_batch_ext_init(ctx);
    int pos = 0;
    const auto submit = [&](const int * ids, int rows, bool all) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < rows; ++i) {
            llama_pos p = pos + i;
            const int at = llama_batch_ext_add_token(batch, 0, ids[i]);
            llama_batch_ext_set_pos(batch, at, &p);
            llama_batch_ext_set_output_logits(batch, at, all || i == rows - 1);
        }
        need(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
        pos += rows;
    };
    for (int a = 4; a < argc; ++a) {
        std::ifstream f(argv[a]);
        const std::string text((std::istreambuf_iterator<char>(f)), {}), name = prompt_loss::name_of(argv[a]);
        std::vector<std::string> chats = {text};
        if (prompt_loss::number("APART")) {
            chats.clear();
            const std::string all = "\n" + text;
            for (size_t at = all.find("\n# "), next; at != std::string::npos; at = next) {
                next = all.find("\n# ", at + 1);
                chats.push_back(all.substr(at + 1, next == std::string::npos ? next : next - at - 1));
            }
            need(chats.size() > 1, "no pieces that begin with # and a title");
        }
        std::vector<llama_token> ids;
        for (const auto & c : chats) {
            std::vector<llama_token> own(c.size() + 8);
            const int n = llama_tokenize(vocab, c.c_str(), (int) c.size(), own.data(), (int) own.size(), true, false);
            need(n > 0, "the text has no tokens");
            own.resize(size_t(n));
            if (chats.size() > 1) { const size_t whole = size_t(prompt_loss::KINDS[0].prompt + prompt_loss::APART_BEHIND + 1); need(own.size() >= whole, "a piece is too short"); own.resize(whole); }
            ids.insert(ids.end(), own.begin(), own.end());
        }
        std::ofstream list(std::string(argv[2]) + "/" + name + ".ids");
        for (const auto t : ids) list << t << "\n";
        need(bool(list), "can't write the tokens");
        std::vector<float> scores;
        prompt_loss::run(argv[2], name, argv[3], std::vector<int>(ids.begin(), ids.end()), words, [&](const int * at, int k) { llama_memory_clear(llama_get_memory(ctx), true); pos = 0; const int first = prompt_loss::cut(k); if (first) submit(at, first, false); submit(at + first, k - first, false); },
            [&](const int * at, int k) {
                submit(at, k, true);
                scores.clear();
                for (int r = 0; r < k; ++r) { const float * s = llama_get_logits_ith(ctx, r); need(s, "no scores"); scores.insert(scores.end(), s, s + words); }
                return (const float *) scores.data();
            });
    }
    llama_batch_ext_free(batch); llama_free(ctx); llama_model_free(model);
    return 0;
}
