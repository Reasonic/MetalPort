// What stock llama.cpp calculates for a Muse prompt, for t_muse_long.mm: the stream after every layer and the scores, of 72 rows.
// muse_dump MODEL TEXT TOKENS OUT. Rows: the last 8 tokens and 64 others spread over the prompt.
// With our fast build's libraries: the weights in the order of the product. DUMP_SCORES=1: without the stream, as asking for it cuts the graph into pieces
// CUTS="S,c S,c" (with DUMP_SCORES): the first S tokens as one prompt, then the rest in pieces of c, each behind what is stored, as in a chat that goes on. Writes OUT-S-c.dump for each
// STARTS="100 120" (with DUMP_SCORES): the first 100 tokens as a prompt of its own, then the first 120, and so on. Rows: the last ones of each, equally many. Their numbers have to divide 72
// ENDS="2120 3000" (with DUMP_SCORES): one prompt, but the rows are the last ones in front of each of these places, equally many
// IDS=1: TEXT has lines "name id id ..." as for t_muse_read.mm, joined in the same way
// OUT: tokens, layers, rows as int32, the tokens, the rows' places, then [layers][rows][6656] and [rows][words] as FP32.
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

constexpr int ROWS = 72, LAYERS = 52, WIDTH = 6656;
struct Want { std::vector<int> at; std::vector<float> stream; int seen = 0; };

static bool look(ggml_tensor * t, bool ask, void * to) {
    int layer = -1;
    if (sscanf(t->name, "l_out-%d", &layer) != 1) return !ask;
    if (ask) return true;
    auto & w = *(Want *) to;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != WIDTH || layer < 0 || layer >= LAYERS) { printf("unexpected %s\n", t->name); exit(1); }
    for (int r = 0; r < ROWS; ++r)       // after the last layer only the rows with scores are left
        ggml_backend_tensor_get(t, w.stream.data() + size_t(layer*ROWS + r)*WIDTH, size_t(t->ne[1] == ROWS ? r : w.at[r])*t->nb[1], WIDTH*4);
    ++w.seen;
    return true;
}

int main(int c, char ** v) {
    if (c != 5) return 2;
    const int n = atoi(v[3]);
    if (n < ROWS || n > 4096) return 2;
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    const auto names = (const char * (*)(const char *)) dlsym(RTLD_DEFAULT, "mp_compact_names");
    const auto type = (ggml_backend_buffer_type_t (*)()) dlsym(RTLD_DEFAULT, "mp_compact_type");
    const char * own = names && type ? names(v[1]) : nullptr;
    const llama_model_tensor_buft_override places[] = {{own, own ? type() : nullptr}, {nullptr, nullptr}};
    if (own) { mp.tensor_buft_overrides = places; mp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO; mp.lazy_mode = LLAMA_LAZY_MODE_ON; }
    auto * m = llama_model_load_from_file(v[1], mp);
    if (!m) return 1;
    Want want;
    for (int i = 0; i < ROWS - 8; ++i) want.at.push_back(i*(n - 8)/(ROWS - 8));
    for (int i = 0; i < 8; ++i) want.at.push_back(n - 8 + i);
    std::vector<int> starts;
    for (const char * kind : {"STARTS", "ENDS"}) if (const char * list = getenv(kind)) {
        std::istringstream all(list);
        std::vector<int> ends;
        for (int one; all >> one;) ends.push_back(one);
        const int each = ends.empty() ? 0 : ROWS/int(ends.size());
        bool right = each && each*int(ends.size()) == ROWS && getenv("DUMP_SCORES") && starts.empty();
        want.at.clear();
        int before = 0;
        for (int s : ends) { right = right && s - each >= before && s <= n; before = s; for (int i = 0; i < each; ++i) want.at.push_back(s - each + i); }
        if (!right) { printf("%s: places in order, at most TOKENS, their number divides %d, and DUMP_SCORES\n", kind, ROWS); return 2; }
        if (!strcmp(kind, "STARTS")) starts = ends;
    }
    if (!starts.empty() && getenv("CUTS")) { printf("STARTS or CUTS\n"); return 2; }
    want.stream.resize(size_t(LAYERS)*ROWS*WIDTH);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = 4096; cp.swa_full = false; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    const bool scores = getenv("DUMP_SCORES");
    if (!scores) { cp.cb_eval = look; cp.cb_eval_user_data = &want; }
    if (own) { cp.kv_unified = false; cp.n_threads = cp.n_threads_batch = 4; }
    auto * x = llama_init_from_model(m, cp);
    if (!x) return 1;
    const auto * words = llama_model_get_vocab(m);
    std::ifstream f(v[2]);
    std::stringstream s;
    s << f.rdbuf();
    std::vector<llama_token> ids;
    if (getenv("IDS")) {
        for (std::string line, name; std::getline(s, line);) { std::istringstream l(line); l >> name; for (int id; l >> id;) ids.push_back(id); }
        for (size_t i = 0; !ids.empty() && ids.size() < size_t(n); ++i) ids.push_back(ids[i]);
        if (ids.empty()) { printf("no tokens\n"); return 1; }
    } else {
        const std::string text = s.str().substr(0, 60000);
        ids.resize(text.size() + 8);
        if (llama_tokenize(words, text.c_str(), int(text.size()), ids.data(), int(ids.size()), true, false) < n) { printf("the text is too short\n"); return 1; }
    }
    ids.resize(size_t(n));
    struct Cut { int first, each; std::string to; };
    std::vector<Cut> cuts;
    if (const char * list = getenv("CUTS")) {
        std::istringstream all(list);
        for (std::string one; all >> one;) {
            int first = 0, each = 0;
            if (!scores || sscanf(one.c_str(), "%d,%d", &first, &each) != 2 || first < 1 || first > n || each < 1) { printf("CUTS=\"S,c S,c\", and DUMP_SCORES\n"); return 2; }
            cuts.push_back({first, each, v[4] + ("-" + std::to_string(first)) + "-" + std::to_string(each) + ".dump"});
        }
    } else cuts.push_back({n, n, v[4]});
    const size_t all = size_t(llama_vocab_n_tokens(words));
    llama_batch b = llama_batch_init(n, 0, 1);
    bool bad = false;
    for (const auto & cut : cuts) {
        std::vector<float> found;       // [rows][words], as a later piece overwrites the scores of an earlier one
        llama_memory_clear(llama_get_memory(x), true);
        for (int s : starts) {
            b.n_tokens = s;
            for (int i = 0; i < s; ++i) { b.token[i] = ids[size_t(i)]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i >= s - ROWS/int(starts.size()); }
            llama_memory_clear(llama_get_memory(x), true);
            if (llama_decode(x, b)) { printf("decoding failed\n"); return 1; }
            for (int i = s - ROWS/int(starts.size()); i < s; ++i) { const float * l = llama_get_logits_ith(x, i); found.insert(found.end(), l, l + all); }
        }
        if (starts.empty()) for (int at = 0, count = cut.first; at < n; at += count, count = std::min(cut.each, n - at)) {
            b.n_tokens = count;
            for (int i = 0; i < count; ++i) { b.token[i] = ids[size_t(at + i)]; b.pos[i] = at + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = cut.first < n && i + 1 == count; }      // a piece ends with a wanted row, as in a chat
            for (int i : want.at) if (i >= at && i < at + count) b.logits[i - at] = 1;
            if (llama_decode(x, b)) { printf("decoding failed\n"); return 1; }
            for (int i : want.at) if (i >= at && i < at + count) { const float * l = llama_get_logits_ith(x, i - at); found.insert(found.end(), l, l + all); }
        }
        if (want.seen != (scores ? 0 : LAYERS) || found.size() != want.at.size()*all) { printf("%d layers and %zu scores seen\n", want.seen, found.size()); return 1; }
        FILE * o = fopen(cut.to.c_str(), "wb");
        if (!o) { printf("can't write %s\n", cut.to.c_str()); return 1; }
        const int head[3] = {n, LAYERS, ROWS};
        fwrite(head, 4, 3, o); fwrite(ids.data(), 4, ids.size(), o); fwrite(want.at.data(), 4, want.at.size(), o); fwrite(want.stream.data(), 4, want.stream.size(), o);
        fwrite(found.data(), 4, found.size(), o);
        const bool wrong = ferror(o) | fclose(o);
        bad |= wrong;
        printf("%s %s, %d tokens%s\n", wrong ? "could not write" : "wrote", cut.to.c_str(), n, own ? ", our fast build" : "");
    }
    llama_batch_free(b); llama_free(x); llama_model_free(m); llama_backend_free();
    return bad;
}
