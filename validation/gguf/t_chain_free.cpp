// t_chain_free MODEL [plain] [BORDER...]: do steps that are queued without waiting survive when the memory view grows? See build_t_chain_free.py.
// plain, for any model: pieces of 8, 8, 16 and 1 tokens across the border, queued behind a prompt batch of a second context.
// Without it, for a model with MTP: for each border (a multiple of 256) it does what the worker does: draft steps at border - 2, - 1, 0 and + 1 in "hold". A prompt batch of the target
// is queued before them, so the GPU is busy for seconds and no step can have run when the buffer is replaced. Then the same steps one after another.
// Passes if nothing fails and both ways pick the same tokens and give the same last scores. Exit code: 0 passed, 1 failed, 2 cannot be tested here.
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
extern const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model *);
struct Api {
    bool (*setup)(ggml_backend_t, const ggml_tensor *, size_t);
    void (*hold)(bool); void (*grab)(bool); void (*choose)(int); void (*feed)(int, int); void (*follow)(int, int);
    void (*flush)(void); const int32_t * (*tokens)(void); const float * (*scores)(void); const float * (*states)(void); void (*drain)(void);
};
static std::string errors;
int main(int c, char ** v) {
    if (c < 2) return 2;
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN && l <= GGML_LOG_LEVEL_ERROR) errors += t; }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    const bool plain = c > 2 && !strcmp(v[2], "plain"); mp.load_mtp = !plain;
    auto * model = llama_model_load_from_file(v[1], mp); if (!model) return 2;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model)), dim = llama_model_n_embd_out(model), steps = 4;
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = 4096; cp.n_ubatch = 2048; cp.n_threads = cp.n_threads_batch = 4; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.kv_unified = false;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 4;
    llama_context_ptr target(llama_init_from_model(model, cp)); if (!target) return 2;
    cp.n_rs_seq = 0; cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP; cp.ctx_other = target.get(); cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    if (plain) { cp.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT; cp.ctx_other = nullptr; }
    llama_context_ptr draft(llama_init_from_model(model, cp)); if (!draft) return 2;
    if (!plain) llama_set_embeddings_nextn(draft.get(), true, true);
    Api api{}; ggml_backend_ptr backend;
    if (!plain) {
        auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU); if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        auto get = dev ? (const void * (*)()) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "mp_chain_api") : nullptr;
        if (!get) { printf("no mp_chain_api\n"); return 2; }
        api = *(const Api *) get(); backend.reset(ggml_backend_dev_init(dev, nullptr));
        const ggml_tensor * table = nullptr; for (const auto & e : llama_internal_get_tensor_map(model)) if (e.first == "token_embd.weight") table = e.second;
        if (!backend || !api.setup(backend.get(), table, dim*sizeof(float))) { printf("no queued draft steps for this model\n"); return 2; }
    }
    const std::vector<float> zero(dim), some(size_t(4096)*dim, .01f);
    const auto submit = [&](llama_context * ctx, int pos, int n, bool output, bool state, llama_token first) {
        auto * b = llama_batch_ext_init(ctx);
        for (int i = 0; i < n; ++i) {
            llama_pos p = pos + i; const int at = llama_batch_ext_add_token(b, 0, i ? (1000 + (i*7919)%5000)%vocab : first%vocab);
            llama_batch_ext_set_pos(b, at, &p); llama_batch_ext_set_output_logits(b, at, output && i == n - 1);
            if (state) llama_batch_ext_set_embd_state(b, at, {i ? some.data() : zero.data(), 1, size_t(dim)});
        }
        const int r = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b); llama_batch_ext_free(b); return r;
    };
    std::vector<int> borders; for (int i = plain ? 3 : 2; i < c; ++i) borders.push_back(atoi(v[i])); if (borders.empty()) borders = {512, 768, 2304, 512, 1024, 3072, 768};      // also from a long chat to a short one
    int bad = 0;
    for (const int border : borders) {
        int32_t picks[2][4] = {}; std::vector<float> last[2]; double queued = 0; errors.clear(); int code = 0;
        for (const bool queue : {true, false}) {        // queued first: the other way would make the buffer large enough
            llama_synchronize(target.get()); llama_synchronize(draft.get());
            llama_memory_clear(llama_get_memory(target.get()), true); llama_memory_clear(llama_get_memory(draft.get()), true);
            const int from = plain ? border - 20 : border - 3;
            for (int i = 0; i < from; i += 2048) code |= submit(draft.get(), i, std::min(2048, from - i), false, !plain, 1000);      // it reads the prompt
            // A chat that was kept: saved, and restored into the empty memory.
            std::vector<uint8_t> chat(llama_state_seq_get_size(draft.get(), 0));
            if (chat.empty() || llama_state_seq_get_data(draft.get(), chat.data(), chat.size(), 0) != chat.size()) code |= 97;
            llama_memory_clear(llama_get_memory(draft.get()), true);
            if (!code && llama_state_seq_set_data(draft.get(), chat.data(), chat.size(), 0) != chat.size()) code |= 97;
            if (plain) {
                const int sizes[] = {8, 8, 16, 1};
                code |= submit(draft.get(), from, 8, false, false, 1001); code |= submit(draft.get(), from + 8, 1, true, false, 1001);       // kept graphs with the smaller view
                llama_synchronize(draft.get());
                if (queue) code |= submit(target.get(), 0, 4096, false, false, 1000);
                const auto t = std::chrono::steady_clock::now();
                for (int i = 0, at = from + 9; i < 4 && !code; at += sizes[i], ++i) {
                    code |= submit(draft.get(), at, sizes[i], i == 3, false, 1002 + i);
                    if (!queue) llama_synchronize(draft.get());
                }
                if (queue) queued = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            } else {
            code |= submit(draft.get(), from, 1, true, true, 1001); llama_synchronize(draft.get());      // the kept graph for one row, with the smaller view
            if (queue) {
                code |= submit(target.get(), 0, 4096, false, false, 1000);
                const auto t = std::chrono::steady_clock::now();
                api.hold(true);
                for (int i = 0; i < steps && !code; ++i) { if (i) api.feed(0, i - 1); code |= submit(draft.get(), border - 2 + i, 1, true, true, 1002); if (!code) api.choose(i); }
                if (!code) api.flush();
                api.hold(false);
                queued = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                const int32_t * p = code ? nullptr : api.tokens(); if (p) memcpy(picks[0], p, sizeof(picks[0])); else code |= 99;
            } else {
                llama_token token = 1002; std::vector<float> state(dim);
                for (int i = 0; i < steps && !code; ++i) {
                    api.hold(true); if (i) api.feed(0, i - 1); code |= submit(draft.get(), border - 2 + i, 1, true, true, token); if (!code) { api.choose(i); api.flush(); } api.hold(false);
                    const int32_t * p = code ? nullptr : api.tokens(); if (p) picks[1][i] = p[i]; else code |= 99;
                    llama_synchronize(draft.get());
                }
            }
            }
            llama_synchronize(target.get()); llama_synchronize(draft.get());
            if (!code) code |= submit(draft.get(), plain ? from + 42 : border + 2, 1, true, !plain, 1003);        // the next step finds an error of the ones before
            if (!code) { llama_synchronize(draft.get()); const float * s = llama_get_logits_ith(draft.get(), -1); if (s) last[!queue].assign(s, s + vocab); else code |= 98; }
            if (code) break;
        }
        const bool same = !code && !memcmp(picks[0], picks[1], sizeof(picks[0])) && last[0].size() == size_t(vocab) && !memcmp(last[0].data(), last[1].data(), vocab*sizeof(float));
        printf("border %5d: %s, queued in %.0f ms, picks %d %d %d %d / %d %d %d %d\n%s", border, code ? "FAILED" : same ? "passed" : "DIFFERENT", queued, picks[0][0], picks[0][1], picks[0][2], picks[0][3],
               picks[1][0], picks[1][1], picks[1][2], picks[1][3], code ? errors.c_str() : ""); fflush(stdout);
        bad |= code || !same;
        if (code) break;            // Metal takes no more graphs after an error
    }
    fflush(stdout); _Exit(bad ? 1 : 0);
}
