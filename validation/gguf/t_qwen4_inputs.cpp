// What rounds in Qwen4's large products? Records real inputs of the products that build_t_qwen4_pieces gives to the Neural Engine, and calculates each
// way to round on the processor, against the same product in 32 bits. Needs the GPU for the model itself.
// usage: t_qwen4_inputs MODEL.gguf TEXT... : the first 2,048 tokens of each text
// The error is |rounded - exact| / |exact| over 128 tokens and 256 rows, the median and the largest of the layers.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <vector>
typedef std::vector<float> Values;
constexpr int TOKENS = 2048, KEEP = 128, ROWS = 256;
static const char * KINDS[] = {"attn_qkv_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_output.weight"};
struct Product { int K = 0; Values x, w, peak, top, size; };      // top, size: the largest weight of each column and its root mean square, over all rows. peak: the largest |x|/size of each column over all tokens of the batch
static std::map<std::pair<int, int>, Product> products;

static bool watch(ggml_tensor * t, bool ask, void *) {
    if (t->op != GGML_OP_MUL_MAT || !t->src[0]) return ask ? false : true;
    int kind = -1, layer = -1;
    for (int k = 0; k < 4; ++k) if (strstr(t->src[0]->name, KINDS[k])) kind = k;
    if (kind < 0 || sscanf(t->src[0]->name, "blk.%d.", &layer) != 1 || (kind < 2 && layer % 4 != 1 && layer != 2)) return ask ? false : true;
    if (ask) return true;
    const ggml_tensor * x = t->src[1], * w = t->src[0];
    const int K = w->ne[0], M = w->ne[1], N = x->ne[1];
    if (x->type != GGML_TYPE_F32 || N != TOKENS) return true;
    Values all(size_t(N)*K);
    ggml_backend_tensor_get(x, all.data(), 0, all.size()*4);
    auto & p = products[{kind, layer}]; p.K = K; p.x.clear(); p.w.clear(); p.peak.assign(K, 0);
    for (int n = 0; n < N; ++n) {
        const float * v = &all[size_t(n)*K]; const float size = std::max(cblas_snrm2(K, v, 1), 1e-30f);
        for (int k = 0; k < K; ++k) p.peak[k] = std::max(p.peak[k], std::fabs(v[k])/size);
        if (n % (N/KEEP) == 0) p.x.insert(p.x.end(), v, v + K);
    }
    const size_t row = ggml_row_size(w->type, K); std::vector<char> raw(row); Values one(K);
    p.top.assign(K, 1e-30f); p.size.assign(K, 1e-30f);
    for (int i = 0; i < M; ++i) {
        ggml_backend_tensor_get(w, raw.data(), size_t(i)*row, row);
        ggml_get_type_traits(w->type)->to_float(raw.data(), one.data(), K);
        for (int k = 0; k < K; ++k) { p.top[k] = std::max(p.top[k], std::fabs(one[k])); p.size[k] += one[k]*one[k]/M; }
        if (i % (M/ROWS) == 0) p.w.insert(p.w.end(), one.begin(), one.end());
    }
    for (float & v : p.size) v = std::sqrt(v);
    return true;
}
static Values times(const Values & x, const Values & w, int K) {
    Values y(KEEP*ROWS);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, KEEP, ROWS, K, 1, x.data(), K, w.data(), K, 0, y.data(), ROWS);
    return y;
}
// Rounds groups of so many columns with one scale each to so many steps on each side of zero.
static Values rounded(Values v, int K, int group, float steps = 127) {
    for (size_t at = 0; at < v.size(); at += group) {
        float top = 1e-30f; const int n = std::min<size_t>(group, K - at % K);
        for (int i = 0; i < n; ++i) top = std::max(top, std::fabs(v[at + i]));
        for (int i = 0; i < n; ++i) v[at + i] = std::rint(v[at + i]*steps/top)*top/steps;
    }
    return v;
}
static double error(const Values & a, const Values & b) {
    double d = 0, s = 0;
    for (size_t i = 0; i < a.size(); ++i) { d += double(a[i] - b[i])*(a[i] - b[i]); s += double(b[i])*b[i]; }
    return std::sqrt(d/s);
}
// The product in two parts: columns with the largest inputs in 32 bits, the others rounded.
static Values apart(const Product & p, int most, const std::function<Values(Values)> & fx, const std::function<Values(Values)> & fw, bool large_weights = true) {
    std::vector<int> order(p.K); for (int k = 0; k < p.K; ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return p.peak[a] > p.peak[b]; });
    std::vector<char> out(p.K); for (int i = 0; i < most; ++i) out[order[i]] = 1;
    Values few = p.x, rest = p.x;
    for (size_t i = 0; i < rest.size(); ++i) (out[i % p.K] ? rest : few)[i] = 0;
    const Values w = fw(p.w); Values y = times(fx(rest), w, p.K); const Values z = times(few, large_weights ? w : p.w, p.K);
    for (size_t i = 0; i < y.size(); ++i) y[i] += z[i];
    return y;
}

// Every column of the weights is divided by a scale of its own and its inputs are multiplied by it. Same cost, but a row's weights are closer in size.
static Values level(const Product & p, const Values & scale, float power, float steps) {
    Values x = p.x, w = p.w;
    for (size_t i = 0; i < w.size(); ++i) w[i] /= std::pow(scale[i % p.K], power);
    for (size_t i = 0; i < x.size(); ++i) x[i] *= std::pow(scale[i % p.K], power);
    return times(steps > 0 ? rounded(x, p.K, p.K, steps) : x, rounded(w, p.K, p.K), p.K);
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }, nullptr);
    ggml_backend_load_all();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2*TOKENS; cp.n_batch = cp.n_ubatch = TOKENS; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.cb_eval = watch;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    for (int a = 2; a < argc; ++a) {
        std::ifstream file(argv[a]); const std::string text((std::istreambuf_iterator<char>(file)), {}); std::vector<llama_token> ids(text.size() + 8);
        if (llama_tokenize(llama_model_get_vocab(model), text.data(), text.size(), ids.data(), ids.size(), true, false) < TOKENS) return 1;
        llama_memory_clear(llama_get_memory(ctx), true); products.clear();
        if (llama_decode(ctx, llama_batch_get_one(ids.data(), TOKENS))) return 1;
        llama_synchronize(ctx);
        typedef std::function<Values(Values)> F; const F same = [](Values v) { return v; };
        auto by = [](int K, int group, float steps = 127) -> F { return [=](Values v) { return rounded(std::move(v), K, group, steps); }; };
        struct Way { const char * name; std::function<Values(const Product &)> run; };
        const std::vector<Way> ways = {
            {"inputs one scale", [&](const Product & p) { return apart(p, 0, by(p.K, p.K), same); }},
            {"inputs, 64 apart", [&](const Product & p) { return apart(p, 64, by(p.K, p.K), same); }},
            {"inputs, 256 apart", [&](const Product & p) { return apart(p, 256, by(p.K, p.K), same); }},
            {"inputs scale per 256", [&](const Product & p) { return apart(p, 0, by(p.K, 256), same); }},
            {"inputs scale per 64", [&](const Product & p) { return apart(p, 0, by(p.K, 64), same); }},
            {"weights one scale", [&](const Product & p) { return apart(p, 0, same, by(p.K, p.K)); }},
            {"weights scale per 256", [&](const Product & p) { return apart(p, 0, same, by(p.K, 256)); }},
            {"both, 64 apart (now)", [&](const Product & p) { return apart(p, 64, by(p.K, p.K), by(p.K, p.K)); }},
            {"now, few exact weights", [&](const Product & p) { return apart(p, 64, by(p.K, p.K), by(p.K, p.K), false); }},
            {"both, 256 apart", [&](const Product & p) { return apart(p, 256, by(p.K, p.K), by(p.K, p.K)); }},
            {"level by top^0.5", [&](const Product & p) { return level(p, p.top, .5f, 16256); }},
            {"level by top", [&](const Product & p) { return level(p, p.top, 1, 16256); }},
            {"level by rms^0.5", [&](const Product & p) { return level(p, p.size, .5f, 16256); }},
            {"level by rms", [&](const Product & p) { return level(p, p.size, 1, 16256); }},
            {"inputs 15 bits, 0 apart", [&](const Product & p) { return apart(p, 0, by(p.K, p.K, 16256), by(p.K, p.K)); }},
        };
        printf("== %s\n%-26s", argv[a], "error in %, median/most");
        for (const char * k : KINDS) printf(" %22s", k);
        puts("");
        for (const auto & way : ways) {
            printf("%-26s", way.name);
            for (int kind = 0; kind < 4; ++kind) {
                std::vector<double> e;
                for (const auto & q : products) if (q.first.first == kind) e.push_back(100*error(way.run(q.second), times(q.second.x, q.second.w, q.second.K)));
                std::sort(e.begin(), e.end());
                if (e.empty()) printf(" %22s", "-"); else printf("        %6.2f / %6.2f ", e[e.size()/2], e.back());
            }
            puts("");
        }
        printf("%-26s", "columns over 6 rms");      // how many columns ever hold a value of more than 6 rms, and the largest value in rms
        for (int kind = 0; kind < 4; ++kind) {
            std::vector<int> n; float top = 0;
            for (const auto & q : products) if (q.first.first == kind) { const float rms = 1/std::sqrt(float(q.second.K)); int c = 0; for (float v : q.second.peak) { c += v > 6*rms; top = std::max(top, v/rms); } n.push_back(c); }
            std::sort(n.begin(), n.end());
            if (n.empty()) printf(" %22s", "-"); else printf("   %5d, largest %6.1f", n[n.size()/2], top);
        }
        puts("");
    }
    llama_free(ctx); llama_model_free(model);
}
