// t_apart_stock MODEL.gguf OUT LENGTH CHATS TEXT.ids ...: stock llama.cpp's side of t_apart.mm. For stretches of each text the scores of the prompt's last token and of the 63 behind it, which come in checks of 8 rows.
// Twice: with the prompt in ubatches of 512 tokens (OUT/512.scores) and of 16 (OUT/16.scores). So it can be seen how far stock is from itself when only the grouping of the prompt changes. [stretch][64][words], FP32
#include "llama.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
static void need(bool ok, const char * what) { if (!ok) { fprintf(stderr, "%s\n", what); exit(1); } }
constexpr int BEHIND = 64, STEP = 8;

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 6, "usage: t_apart_stock MODEL.gguf OUT LENGTH CHATS TEXT.ids ...");
    const int length = atoi(argv[3]), chats = atoi(argv[4]);
    llama_backend_init();
    llama_model_tensor_buft_override cpu[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON; mp.tensor_buft_overrides = cpu;
    auto * model = llama_model_load_from_file(argv[1], mp);
    need(model, "model failed to load");
    const size_t words = size_t(llama_vocab_n_tokens(llama_model_get_vocab(model)));
    for (const int rows : {512, 16}) {
        auto cp = llama_context_default_params();
        cp.n_ctx = uint32_t(length + 2*BEHIND); cp.n_batch = uint32_t(std::max(512, length)); cp.n_ubatch = uint32_t(rows); cp.n_threads = cp.n_threads_batch = 4;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.kv_unified = false;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = STEP;
        auto * ctx = llama_init_from_model(model, cp);
        need(ctx, "context failed");
        auto * batch = llama_batch_ext_init(ctx);
        FILE * f = fopen((std::string(argv[2]) + "/" + std::to_string(rows) + ".scores").c_str(), "wb");
        need(f, "can't write the scores");
        int pos = 0, all = 0;
        const auto submit = [&](const int * ids, int count, int wanted) {
            llama_batch_ext_clear(batch);
            for (int i = 0; i < count; ++i) {
                llama_pos p = pos + i;
                const int at = llama_batch_ext_add_token(batch, 0, ids[i]);
                llama_batch_ext_set_pos(batch, at, &p);
                llama_batch_ext_set_output_logits(batch, at, i >= count - wanted);
            }
            need(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
            pos += count;
            for (int r = 0; r < wanted; ++r) { const float * s = llama_get_logits_ith(ctx, count - wanted + r); need(s && fwrite(s, 4, words, f) == words, "no scores"); }
        };
        for (int a = 5; a < argc; ++a) {
            std::ifstream in(argv[a]);
            const std::vector<int> ids((std::istream_iterator<int>(in)), {});
            const int step = length + BEHIND;
            need(int(ids.size()) >= step, "the text is too short");
            for (int i = 0; i < chats && (i + 1)*step <= int(ids.size()); ++i, ++all) {
                const int * at = ids.data() + i*step;
                llama_memory_clear(llama_get_memory(ctx), true); pos = 0;
                submit(at, length, 1);
                for (int from = length; from < step - 1; from += STEP) { const int n = std::min(STEP, step - 1 - from); submit(at + from, n, n); }
            }
        }
        need(!fclose(f), "the scores are not complete");
        printf("stock, ubatches of %d: %d stretches, %zu words\n", rows, all, words);
        llama_batch_ext_free(batch); llama_free(ctx);
    }
    llama_model_free(model);
    return 0;
}
