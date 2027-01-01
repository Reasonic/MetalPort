// Reference values for Muse's draft on our own engine, from llama.cpp as it is, with the real weights.
// usage: t_core_draft_ref TARGET.gguf DRAFT.gguf TEXT OUT TOKENS STEP
// Reads TOKENS tokens of the text with the target and keeps the five layer inputs the draft takes. Then, every STEP tokens from 100 on, one draft pass behind the
// tokens before it, with 8 and with 16 places: its candidates and pair scores. For the first, a middle and the last of these passes also the values of every step.
// OUT: records of  char name[32], int32 at (number of tokens before the pass), int32 rows, int32 columns, then rows*columns FP32. Tokens are written as FP32 too.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static void need(bool ok, const char * what) { if (!ok) { printf("%s\n", what); exit(1); } }
static FILE * out;
static void put(const char * name, int at, int rows, int columns, const float * x) {
    char n[32] = {}; snprintf(n, sizeof n, "%s", name);
    const int32_t h[3] = {at, rows, columns};
    need(fwrite(n, 32, 1, out) == 1 && fwrite(h, 12, 1, out) == 1 && fwrite(x, 4, size_t(rows)*columns, out) == size_t(rows)*columns, "cannot write");
}
static int watching = -1;
static const char * prefixes[] = {"inp_noise_embd", "noise_norm", "attn_conv_in", "Qcur-", "Kcur-", "Vcur-", "attn_conv_out", "ffn_norm", "ffn_conv_in", "ffn_out", "ffn_conv_out", "l_out", "result_norm", "inp_g_embeddings", "Kcur_injected", "Vcur_injected"};
static bool look(ggml_tensor * t, bool ask, void *) {
    bool mine = false;
    if (watching >= 0) for (auto p : prefixes) mine |= !strncmp(t->name, p, strlen(p)) && !strchr(t->name, ' ');
    if (ask) return mine;
    if (!mine || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return true;
    std::vector<float> x(ggml_nelements(t));
    ggml_backend_tensor_get(t, x.data(), 0, ggml_nbytes(t));
    const int rows = int(t->ne[3]*t->ne[2]*(t->ne[2] > 1 ? 1 : t->ne[1]));
    put(t->name, watching, rows, int(x.size()/rows), x.data());
    return true;
}

int main(int argc, char ** argv) {
    need(argc == 7, "usage: TARGET DRAFT TEXT OUT TOKENS STEP");
    const int want = atoi(argv[5]), step = atoi(argv[6]);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    auto * target = llama_model_load_from_file(argv[1], mp), * draft = llama_model_load_from_file(argv[2], mp);
    need(target && draft, "cannot load a model");
    std::ifstream f(argv[3]); const std::string text((std::istreambuf_iterator<char>(f)), {});
    const auto * vocab = llama_model_get_vocab(target);
    std::vector<llama_token> ids(text.size() + 8);
    const int n = std::min(want + 1, llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), int(ids.size()), true, false));
    need(n == want + 1, "the text is too short");
    ids.resize(n);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = 512; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.no_perf = true;
    auto * tc = llama_init_from_model(target, cp); need(tc, "no context for the target");
    auto dp = cp; dp.ctx_other = tc; dp.cb_eval = look;
    auto * dc = llama_init_from_model(draft, dp); need(dc, "no context for the draft");
    const int layers = int(llama_model_target_layer_ids_n(draft)), width = llama_model_n_embd(target), mask = llama_vocab_mask(llama_model_get_vocab(draft));
    const int32_t * which = llama_model_target_layer_ids(draft);
    for (int k = 0; k < layers; ++k) llama_set_embeddings_layer_inp(tc, which[k], true);
    llama_set_embeddings_nextn(dc, true, false); llama_set_causal_attn(dc, false);
    out = fopen(argv[4], "wb"); need(out, "cannot write the output");
    std::vector<float> tokens(ids.begin(), ids.end()), inputs(size_t(want)*layers*width);
    put("tokens", 0, 1, n, tokens.data());
    printf("%d tokens, mask %d, layers", want, mask); for (int k = 0; k < layers; ++k) printf(" %d", which[k]); puts("");
    auto * tb = llama_batch_ext_init(tc), * db = llama_batch_ext_init(dc);
    for (int at = 0; at < want; at += 512) {
        const int count = std::min(512, want - at);
        llama_batch_ext_clear(tb);
        for (int i = 0; i < count; ++i) { const llama_pos p = at + i; const int k = llama_batch_ext_add_token(tb, 0, ids[at + i]); need(llama_batch_ext_set_pos(tb, k, &p) && llama_batch_ext_set_output_logits(tb, k, i + 1 == count), "batch"); }
        need(!llama_process(tc, LLAMA_PROCESS_TYPE_DECODE, tb), "the target failed"); llama_synchronize(tc);
        for (int k = 0; k < layers; ++k) { const float * x = llama_get_embeddings_layer_inp(tc, which[k]); need(x, "no layer input"); for (int i = 0; i < count; ++i) memcpy(&inputs[(size_t(at + i)*layers + k)*width], x + size_t(i)*width, width*4ul); }
    }
    put("inputs", 0, want, layers*width, inputs.data());
    std::vector<int> places; for (int at = 100; at <= want; at += step) places.push_back(at);
    int fed = 0;
    for (size_t i = 0; i < places.size(); ++i) {
        const int at = places[i]; const bool all = i == 0 || i == places.size()/3 || i + 1 == places.size();
        watching = all ? at : -1;
        for (; fed < at;) {
            const int count = std::min(512, at - fed);
            llama_batch_ext_clear(db);
            for (int k = 0; k < count; ++k) { const llama_pos p = fed + k; const int j = llama_batch_ext_add_embd(db, 0, {&inputs[size_t(fed + k)*layers*width], 1, size_t(layers)*width}); need(j >= 0 && llama_batch_ext_set_pos(db, j, &p), "draft batch"); }
            need(!llama_process(dc, LLAMA_PROCESS_TYPE_DECODE, db), "the draft's feed failed"); fed += count;
        }
        for (int block : {8, 16}) {
            llama_batch_ext_clear(db);
            for (int k = 0; k < block; ++k) { const llama_pos p = at + k; const int j = llama_batch_ext_add_token(db, 0, k ? mask : ids[at]); need(llama_batch_ext_set_pos(db, j, &p) && llama_batch_ext_set_output_logits(db, j, true), "draft batch"); }
            need(!llama_process(dc, LLAMA_PROCESS_TYPE_DECODE, db), "the draft failed"); llama_synchronize(dc);
            const float * pairs = llama_get_embeddings_nextn(dc); need(pairs, "no pair scores");
            std::vector<float> keep; for (int k = 0; k < block; ++k) keep.insert(keep.end(), pairs + size_t(k)*width, pairs + size_t(k)*width + 272);
            put("pairs", at, block, 272, keep.data());
            need(llama_memory_seq_rm(llama_get_memory(dc), 0, at, -1), "cannot take the block back");
        }
    }
    need(!fclose(out), "cannot write"); printf("%zu passes\nfinished\n", places.size());
    llama_batch_ext_free(tb); llama_batch_ext_free(db); llama_free(dc); llama_free(tc); llama_model_free(draft); llama_model_free(target); llama_backend_free();
}
