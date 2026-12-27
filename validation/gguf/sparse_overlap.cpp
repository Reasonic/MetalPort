// How much do consecutive queries share the cache rows chosen by sparse attention?
// sparse_overlap MODEL IDS_FILE      IDS_FILE holds: prompt_count output_count ids...
// Prints counts only, never tokens. "union" is distinct rows read by a window of queries.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

struct Sum { double selected = 0, runs = 0; std::map<int, double> cells, tiles; int layers = 0; int64_t rows = 0, keys = 0; };
static std::map<int, Sum> chunks;
static int chunk = 0;
static const int WINDOWS[] = {2, 4, 8, 16, 32, 64, 128};

static bool watch(ggml_tensor * t, bool ask, void *) {
    if (strncmp(t->name, "indexer_sel-", 12)) return !ask;
    if (ask) return true;
    const int64_t keys = t->ne[0], rows = t->ne[1];
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<uint8_t> on(keys*rows);
    for (int64_t i = 0; i < keys*rows; ++i) {
        const float x = t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((ggml_fp16_t *) raw.data())[i]) : ((float *) raw.data())[i];
        on[i] = x > -1e4f;
    }
    Sum & s = chunks[chunk];
    s.rows = rows; s.keys = keys; ++s.layers;
    for (int64_t r = 0; r < rows; ++r) for (int64_t k = 0; k < keys; ++k) if (on[r*keys + k]) {
        ++s.selected;
        s.runs += k == 0 || !on[r*keys + k - 1];
    }
    for (int w : WINDOWS) for (int64_t r = 0; r < rows; r += w) {
        std::vector<uint8_t> any(keys);
        for (int64_t q = r; q < std::min(rows, r + w); ++q) for (int64_t k = 0; k < keys; ++k) any[k] |= on[q*keys + k];
        for (int64_t k = 0; k < keys; ++k) s.cells[w] += any[k];
        for (int64_t k = 0; k < keys; k += 32) s.tiles[w] += 32*(std::find(any.begin() + k, any.begin() + std::min(keys, k + 32), 1) != any.begin() + std::min(keys, k + 32));
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    for (int i = 0; i < llama_model_meta_count(model); ++i) {
        char key[256], val[256];
        llama_model_meta_key_by_index(model, i, key, sizeof key);
        if (!strstr(key, "attention") && !strstr(key, "indexer")) continue;
        llama_model_meta_val_str_by_index(model, i, val, sizeof val);
        printf("%s = %.120s\n", key, val);
    }
    std::ifstream file(argv[2]);
    int n = 0, skip = 0;
    file >> n >> skip;
    std::vector<llama_token> ids(n);
    for (auto & id : ids) file >> id;
    auto cp = llama_context_default_params();
    cp.n_ctx = n + 64;
    cp.n_batch = cp.n_ubatch = 2048;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = watch;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    for (int at = 0; at < n; at += 2048, ++chunk) {
        if (llama_decode(ctx, llama_batch_get_one(ids.data() + at, std::min(2048, n - at)))) return 1;
    }
    for (auto & [c, s] : chunks) {
        const double q = double(s.rows)*s.layers;
        printf("chunk %d layers %d keys %lld rows %lld selected/query %.0f run length %.1f | reads vs one per query:", c, s.layers, (long long) s.keys, (long long) s.rows, s.selected/q, s.selected/s.runs);
        for (int w : WINDOWS) printf("  w%d union %.0f (%.2fx less, tiles %.0f)", w, s.cells[w]*w/q, s.selected/s.cells[w], s.tiles[w]*w/q);
        printf("\n");
    }
    fflush(stdout);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
