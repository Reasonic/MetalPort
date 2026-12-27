// What do the rough scores of the two-step output head do to probabilities, and does a constant shift repair it?
// CPU arithmetic on real states. tail MODEL GGUF_WITH_OUTPUT IDS_FILE...   IDS_FILE: prompt count, scored count, ids
// Blocks of 32 rows with a rough score within 8 of the best are exact, all others rough minus the shift.
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

struct Block { uint8_t low[128], high[64], scales[16]; uint16_t d; };
static_assert(sizeof(Block) == 210, "Q6_K block");
static float half(uint16_t h) { __fp16 v; memcpy(&v, &h, 2); return v; }

struct Grab { std::vector<float> rows; int dim = 0; };
static bool look(ggml_tensor * t, bool ask, void * data) {
    const bool hit = !strcmp(t->name, "result_norm");
    if (ask) return hit;
    if (hit) {
        auto & g = *(Grab *) data;
        const size_t at = g.rows.size(), n = ggml_nelements(t);
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) abort();
        g.dim = t->ne[0]; g.rows.resize(at + n);
        ggml_backend_tensor_get(t, g.rows.data() + at, 0, n*4);
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    auto gp = gguf_init_params{true, nullptr};
    auto * g = gguf_init_from_file(argv[2], gp);
    const int64_t id = g ? gguf_find_tensor(g, "output.weight") : -1;
    if (id < 0 || gguf_get_tensor_type(g, id) != GGML_TYPE_Q6_K) { puts("no Q6_K output.weight"); return 1; }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    Grab grab;
    const int N = 2048;
    std::vector<int> group, next;     // text of each state, and the token that follows it
    for (int f = 3; f < argc; ++f) {
        if (!std::ifstream(argv[f])) continue;
        std::ifstream file(argv[f]); int n, count; file >> n >> count;
        std::vector<llama_token> ids(n + count); for (auto & x : ids) file >> x;
        const int take = std::min<int>(N, ids.size()), out = std::min(count, take/4);
        ids.erase(ids.begin(), ids.end() - take);
        auto cp = llama_context_default_params();
        cp.n_ctx = N + 64; cp.n_batch = cp.n_ubatch = N; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = N;
        cp.cb_eval = look; cp.cb_eval_user_data = &grab;
        auto * ctx = llama_init_from_model(model, cp);
        if (!ctx) return 1;
        const size_t before = grab.rows.size();
        auto batch = llama_batch_init(take, 0, 1);
        batch.n_tokens = take;
        for (int i = 0; i < take; ++i) { batch.token[i] = ids[i]; batch.pos[i] = i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = i >= take - out; }
        if (llama_decode(ctx, batch)) return 1;
        llama_synchronize(ctx);
        const int got = grab.dim ? (grab.rows.size() - before)/grab.dim : 0;
        printf("%s states %d\n", argv[f], got);
        if (got != out) return 1;
        for (int i = take - out; i < take; ++i) next.push_back(i + 1 < take ? ids[i+1] : -1);
        group.insert(group.end(), got, f - 3);
        llama_batch_free(batch); llama_free(ctx);
    }
    const int D = grab.dim, P = group.size();
    int fd = open(argv[2], O_RDONLY); struct stat st; fstat(fd, &st);
    const auto * raw = (const uint8_t *) mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    const auto * W = (const Block *) (raw + gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id));
    const int per = D/256, R = gguf_get_tensor_size(g, id)/sizeof(Block)/per, step = 4096;
    printf("rows %d dim %d states %d\n", R, D, P);

    // bits kept of the six: 6, 3 or 2. The middle of the dropped range stands in for it.
    auto decode = [&](int first, int count, int bits, float * out) {
        const int drop = 6 - bits; const float mid = ((1 << drop) - 1)/2.f - 32;
        dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t r) {
            for (int b = 0; b < per; ++b) {
                const Block & k = W[size_t(first + r)*per + b]; const float d = half(k.d);
                for (int i = 0; i < 256; ++i) {
                    const int part = i%128, half_ = i/128, lo = (k.low[half_*64 + part%64] >> (part/64*4)) & 15;
                    const int hi = (k.high[half_*32 + part%32] >> (part/32*2)) & 3;
                    const int q = lo | hi << 4;
                    out[r*D + b*256 + i] = d*(int8_t) k.scales[i/16]*(((q >> drop) << drop) + mid);
                }
            }
        });
    };
    const float shifts[] = {0, -.2f, -.3f, -.4f, -.5f, -.6f};
    const int S = std::size(shifts), B = (R + 31)/32;
    std::vector<float> w(size_t(step)*D), exact(size_t(step)*P), rough(size_t(step)*P), top(P, -INFINITY), block(size_t(B)*P, -INFINITY), norm(P);
    auto scores = [&](int r, int c, int bits, std::vector<float> & out) {
        decode(r, c, bits, w.data());
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, c, P, D, 1, w.data(), D, grab.rows.data(), D, 0, out.data(), P);
    };
    for (int p = 0; p < P; ++p) norm[p] = cblas_snrm2(D, grab.rows.data() + size_t(p)*D, 1);
    for (int r = 0; r < R; r += step) {
        const int c = std::min(step, R - r); scores(r, c, 2, rough);
        for (int i = 0; i < c; ++i) for (int p = 0; p < P; ++p) {
            const float v = rough[size_t(i)*P + p]; float & b = block[size_t((r + i)/32)*P + p];
            b = std::max(b, v); top[p] = std::max(top[p], v);
        }
    }
    for (float margin : {6.f, 8.f, 9.f, 10.f, 12.f}) {
    double reread = 0; for (size_t b = 0; b < block.size(); ++b) reread += block[b] >= top[b%P] - margin;
    printf("MARGIN %.0f, rereads %.2f%% of the blocks\n", margin, 100*reread/block.size());
    // Sums of exp(score - top): exact, kept exact blocks, rough blocks before the shift. Errors of the rough blocks, also weighted.
    std::vector<double> all(P), kept(P), far(P), farTrue(P), e1(P), e2(P), count(P); std::vector<float> want(P), got(P); std::vector<char> near(P, 1);
    for (int r = 0; r < R; r += step) {
        const int c = std::min(step, R - r); scores(r, c, 6, exact); scores(r, c, 2, rough);
        for (int i = 0; i < c; ++i) for (int p = 0; p < P; ++p) {
            const float e = exact[size_t(i)*P + p], a = rough[size_t(i)*P + p]; const bool in = block[size_t((r + i)/32)*P + p] >= top[p] - margin;
            const double x = exp(double(e - top[p])); all[p] += x;
            if (in) kept[p] += x; else { far[p] += exp(double(a - top[p])); farTrue[p] += x; e1[p] += a - e; e2[p] += double(a - e)*(a - e); ++count[p]; }
            if (r + i == next[p]) { want[p] = e; got[p] = in ? e : a; near[p] = in; }
        }
    }
    auto line = [&](const char * name, const std::function<double(int)> & shift) {
        double z = 0, za = 0, worst = 0, nll = 0, sq = 0; int n = 0;
        for (int p = 0; p < P; ++p) {
            const double d = log((kept[p] + far[p]*exp(-shift(p)))/all[p]);
            z += d/P; za += fabs(d)/P; worst = std::max(worst, fabs(d));
            if (next[p] >= 0) { const double l = d - (got[p] - (near[p] ? 0 : shift(p)) - want[p]); nll += l; sq += l*l; ++n; }
        }
        nll /= n; printf("%-22s log sum %+.4f, size %.4f, worst %.3f | log perplexity %+.3f%% +- %.3f\n", name, z, za, worst, 100*nll, 100*sqrt((sq/n - nll*nll)/n));
    };
    double weight = 0, true_nll = 0, fars = 0, mean = 0, err = 0, ratio = 0; int n = 0;
    for (int p = 0; p < P; ++p) { weight += farTrue[p]/all[p]/P; const double m = e1[p]/count[p], v = e2[p]/count[p] - m*m; mean += m/P; err += sqrt(v)/P; ratio += v/(norm[p]*norm[p])/P;
        if (next[p] >= 0) { true_nll += log(all[p]) + top[p] - want[p]; fars += !near[p]; ++n; } }
    printf("probability in the rough blocks %.3f%%, their error: mean %+.3f, size %.3f | exact log perplexity %.4f, next token in a rough block %.2f%%\n", 100*weight, mean, err, true_nll/n, 100*fars/n);
    printf("variance of the error / squared length of the state %.4e\n", ratio);
    for (int s = 0; s < S; ++s) { char name[32]; snprintf(name, sizeof name, "shift %.2f", shifts[s]); line(name, [&](int) { return shifts[s]; }); }
    line("perfect", [&](int p) { return log(far[p]/farTrue[p]); });
    // Each text by itself, at no shift and at -0.4.
    for (int f = 3; f < argc; ++f) { double a = 0, b = 0, k = 0; for (int p = 0; p < P; ++p) if (group[p] == f - 3) { a += log((kept[p] + far[p])/all[p]); b += log((kept[p] + far[p]*exp(.4))/all[p]); ++k; }
        if (k) printf("   text %d: log sum %+.4f, with -0.40 %+.4f, states %.0f\n", f - 3, a/k, b/k, k); }
    }
}
