// Values of stock llama.cpp to compare our own engine with (t_core.mm).
//   t_core_values MODEL TEXT PROMPT OUT WIDTH...
// Reads PROMPT tokens of TEXT, then 3 checks for each width, all rows kept. Writes
//   OUT.tokens  int32: PROMPT, number of widths, the widths, then the text's tokens
//   OUT.scores  the raw scores of every row
//   OUT.values  of the first check of each width: name (24 bytes), layer, rows, width, 0, then the numbers
// ONE_BY_ONE=1: the rows of a check go in one at a time, in the same files. Against the files without it, that shows how much llama.cpp differs from itself
// NO_FLASH=1: without the fast attention, which rounds its questions to FP16 the same way for any number of rows. With ONE_BY_ONE more precise
// PIECE=1: the prompt goes in one token at a time. In larger pieces its products round their inputs to FP16, and the stored keys and values carry that
// ROOM=12288: tokens that the chat has room for, 4,096 without it
// With "-" for OUT it only takes the times of 20 checks of each width. In one of our fast builds (MP_M2_UNIT=1) that is today's engine, with its
// smaller weights if it has them.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static void need(bool ok, const char * what) { if (!ok) { fprintf(stderr, "%s\n", what); exit(1); } }
static FILE * out = nullptr;                // set while values are wanted
struct Record { std::string name; int layer, width; std::vector<float> v; };
static std::vector<Record> records;         // of one check, in the order of the parts
static bool watch(ggml_tensor * t, bool ask, void *) {
    if (!out) return !ask;
    std::string name = t->name;
    int layer = -1;
    if (const auto at = name.rfind('-'); at != std::string::npos) {
        if (name.find_first_not_of("0123456789", at + 1) != std::string::npos) return !ask;        // "l_last-2 (reshaped)" is another view of l_last-2, not more rows
        layer = atoi(name.c_str() + at + 1); name.resize(at);
    }
    bool wanted = false;
    for (const char * n : {"attn_norm", "attn_o_proj", "ffn_inp", "ffn_norm", "ffn_out", "l_out", "result_norm", "linear_attn_out", "attn_output", "l_last"}) wanted |= name == n;
    if (!wanted) return !ask;
    if (ask) return true;
    need(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t), "values in another form than expected");
    std::vector<float> v(size_t(ggml_nelements(t)));
    ggml_backend_tensor_get(t, v.data(), 0, v.size()*4);
    for (auto & r : records) if (r.name == name && r.layer == layer) { r.v.insert(r.v.end(), v.begin(), v.end()); return true; }
    records.push_back({name, layer, int(name == "l_last" ? t->ne[0]*t->ne[1] : t->ne[0]), std::move(v)});        // l_last: all streams of Qwen4
    return true;
}
static void write_records(FILE * f) {
    for (const auto & r : records) {
        char head[24] = {};
        strncpy(head, r.name.c_str(), sizeof head - 1);
        const int32_t sizes[4] = {r.layer, int32_t(r.v.size()/size_t(r.width)), r.width, 0};
        need(fwrite(head, 1, sizeof head, f) == sizeof head && fwrite(sizes, 4, 4, f) == 4 && fwrite(r.v.data(), 4, r.v.size(), f) == r.v.size(), "writing the values failed");
    }
    records.clear();
}

int main(int argc, char ** argv) {
    need(argc >= 6, "usage: t_core_values MODEL TEXT PROMPT OUT WIDTH...");
    std::ifstream file(argv[2]);
    const std::string text((std::istreambuf_iterator<char>(file)), {}), to = argv[4];
    const int prompt = atoi(argv[3]);
    std::vector<int32_t> widths;
    for (int i = 5; i < argc; ++i) widths.push_back(atoi(argv[i]));
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    const bool times = to == "-";
    const auto names = reinterpret_cast<const char * (*)(const char *)>(dlsym(RTLD_DEFAULT, "mp_compact_names"));
    const auto type = reinterpret_cast<ggml_backend_buffer_type_t (*)()>(dlsym(RTLD_DEFAULT, "mp_compact_type"));
    const char * smaller = times && names && type ? names(argv[1]) : nullptr;
    const llama_model_tensor_buft_override places[] = {{smaller, smaller ? type() : nullptr}, {nullptr, nullptr}};
    mp.tensor_buft_overrides = places;
    mp.load_mode = smaller ? LLAMA_LOAD_MODE_DIRECT_IO : LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    auto * model = llama_model_load_from_file(argv[1], mp);
    need(model, "model failed to load");
    const auto * vocab = llama_model_get_vocab(model);
    const size_t words = size_t(llama_vocab_n_tokens(vocab));
    std::vector<llama_token> ids(text.size() + 8);
    const int n = llama_tokenize(vocab, text.c_str(), int(text.size()), ids.data(), int(ids.size()), true, false);
    auto cp = llama_context_default_params();
    const int room = getenv("ROOM") ? atoi(getenv("ROOM")) : 4096;
    cp.n_ctx = uint32_t(room); cp.n_batch = uint32_t(room); cp.n_ubatch = getenv("PIECE") ? uint32_t(atoi(getenv("PIECE"))) : 512; cp.flash_attn_type = getenv("NO_FLASH") ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.kv_unified = false;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 16;
    if (!times) cp.cb_eval = watch;
    auto * ctx = llama_init_from_model(model, cp);
    need(ctx, "context failed");
    auto * batch = llama_batch_ext_init(ctx);
    auto submit = [&](int from, int rows, bool all) {
        need(from + rows < n && from + rows <= room, "text too short");
        llama_batch_ext_clear(batch);
        for (int i = 0; i < rows; ++i) {
            llama_pos pos = from + i;
            const int at = llama_batch_ext_add_token(batch, 0, ids[size_t(pos)]);
            llama_batch_ext_set_pos(batch, at, &pos);
            llama_batch_ext_set_output_logits(batch, at, all || i == rows - 1);
        }
        need(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
        llama_synchronize(ctx);
    };
    submit(0, prompt, false);
    if (times) {
        int at = prompt;
        printf("rows     ms a check    best      %s weights\n", smaller ? "smaller" : "usual");
        for (const int rows : widths) {
            std::vector<double> ms;
            for (int i = 0; i < 23; ++i, at += rows) {
                const auto began = std::chrono::steady_clock::now();
                submit(at, rows, true);
                if (i >= 3) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
            }
            std::sort(ms.begin(), ms.end());
            printf("%4d %14.2f %7.2f\n", rows, ms[ms.size()/2], ms[0]);
        }
        llama_free(ctx); llama_model_free(model);               // without this ggml stops the program with an error when it ends
        return 0;
    }
    FILE * scores = fopen((to + ".scores").c_str(), "wb"), * values = fopen((to + ".values").c_str(), "wb"), * tokens = fopen((to + ".tokens").c_str(), "wb");
    need(scores && values && tokens, "cannot write the files");
    int at = prompt;
    for (const int rows : widths) for (int check = 0; check < 3; ++check) {
        const int step = getenv("ONE_BY_ONE") ? 1 : rows;
        for (int i = 0; i < rows; i += step, at += step) {
            out = check ? nullptr : values;
            submit(at, step, true);
            out = nullptr;
            for (int r = 0; r < step; ++r) { const float * x = llama_get_logits_ith(ctx, r); need(x && fwrite(x, 4, words, scores) == words, "writing the scores failed"); }
        }
        write_records(values);
    }
    std::vector<int32_t> head = {prompt, int32_t(widths.size())};
    head.insert(head.end(), widths.begin(), widths.end());
    need(fwrite(head.data(), 4, head.size(), tokens) == head.size() && fwrite(ids.data(), 4, size_t(n), tokens) == size_t(n), "writing the tokens failed");
    need(!fclose(scores) && !fclose(values) && !fclose(tokens), "closing the files failed");
    printf("%d tokens, %d of them read, %zu widths\n", n, at, widths.size());
    llama_free(ctx); llama_model_free(model);
}
