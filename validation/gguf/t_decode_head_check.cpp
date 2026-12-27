// Can a cheap first pass over the output weights find the exact best token? CPU arithmetic on real states.
// head MODEL GGUF_WITH_OUTPUT IDS_FILE...   IDS_FILE: prompt count, output count, ids
// For each cheap version: rank of the exact best token, the margin needed to keep it, and how many
// 32-row blocks a second exact pass would have to read.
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
    std::vector<int> group;           // text of each state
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
    std::vector<float> w(size_t(step)*D), cov(size_t(D)*D), exact(size_t(step)*P);
    for (int r = 0; r < R; r += step) {
        const int c = std::min(step, R - r);
        decode(r, c, 6, w.data());
        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, D, c, 1, w.data(), D, 1, cov.data(), D);
    }
    std::vector<float> eig(D); {
        __LAPACK_int n = D, lwork = -1, liwork = -1, info = 0, iw; float q;
        ssyevd_("V", "L", &n, cov.data(), &n, eig.data(), &q, &lwork, &iw, &liwork, &info);
        lwork = q; liwork = iw; std::vector<float> work(lwork); std::vector<__LAPACK_int> iwork(liwork);
        ssyevd_("V", "L", &n, cov.data(), &n, eig.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info) return 1;
        double all = 0, part = 0; for (float e : eig) all += e;
        for (int i = 0; i < D; ++i) { part += eig[D-1-i]; if (i+1 == 128 || i+1 == 256 || i+1 == 512 || i+1 == 1024) printf("top %d directions hold %.3f of the weight energy\n", i+1, part/all); }
    }
    // Rows of cov are eigenvectors, smallest first.
    struct Way { const char * name; int bits, dims; double bytes; };
    const Way ways[] = {{"3 high bits", 3, 0, 8*(96+18.)}, {"2 high bits", 2, 0, 8*(64+18.)}};
    std::vector<float> best(P, -INFINITY); std::vector<int> arg(P);
    for (int way = -1; way < int(std::size(ways)); ++way) {
        std::vector<float> top(P, -INFINITY), mine(P), blocks(size_t((R + 31)/32)*P, -INFINITY); std::vector<int> above(P);
        std::vector<double> se(P), sv(P), sm(P), em(P);
        std::vector<float> px, pw, approx(size_t(step)*P);
        const int k = way >= 0 ? ways[way].dims : 0;
        if (k) { px.resize(size_t(P)*k); pw.resize(size_t(step)*k);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, P, k, D, 1, grab.rows.data(), D, cov.data() + size_t(D-k)*D, D, 0, px.data(), k); }
        for (int pass = 0; pass < (way < 0 ? 1 : 2); ++pass) for (int r = 0; r < R; r += step) {
            const int c = std::min(step, R - r);
            decode(r, c, 6, w.data());
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, c, P, D, 1, w.data(), D, grab.rows.data(), D, 0, exact.data(), P);
            if (way < 0) { for (int i = 0; i < c; ++i) for (int p = 0; p < P; ++p) if (exact[size_t(i)*P + p] > best[p]) best[p] = exact[size_t(i)*P + p], arg[p] = r + i; continue; }
            if (k) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, c, k, D, 1, w.data(), D, cov.data() + size_t(D-k)*D, D, 0, pw.data(), k);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, c, P, k, 1, pw.data(), k, px.data(), k, 0, approx.data(), P);
            } else { decode(r, c, ways[way].bits, w.data());
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, c, P, D, 1, w.data(), D, grab.rows.data(), D, 0, approx.data(), P); }
            for (int i = 0; i < c; ++i) for (int p = 0; p < P; ++p) {
                const float a = approx[size_t(i)*P + p], e = exact[size_t(i)*P + p];
                if (pass) { above[p] += a > mine[p]; continue; }
                if (r + i == arg[p]) mine[p] = a;
                top[p] = std::max(top[p], a);
                float & b = blocks[size_t((r + i)/32)*P + p]; b = std::max(b, a);
                em[p] += a - e; se[p] += double(a - e)*(a - e); sm[p] += e; sv[p] += double(e)*e;
            }
        }
        if (way < 0) continue;
        std::vector<double> need(P), ratio(P); double err = 0, spread = 0; int miss = 0;
        for (int p = 0; p < P; ++p) {
            const double sd = sqrt(sv[p]/R - pow(sm[p]/R, 2)), e = sqrt(se[p]/R - pow(em[p]/R, 2));
            need[p] = top[p] - mine[p]; ratio[p] = need[p]/e; err += e/P; spread += sd/P; miss += need[p] > 0;
        }
        auto q = [](std::vector<double> v, double f) { std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, size_t(f*v.size()))]; };
        printf("%-16s %3.0f%% of the bytes, score spread %.2f, error %.2f, best token not first in %.2f%%, worst rank %d\n", ways[way].name, 100*ways[way].bytes/(per*210), spread, err, 100.*miss/P, 1 + *std::max_element(above.begin(), above.end()));
        printf("   margin needed: 99%% %.2f, 99.9%% %.2f, worst %.2f (%.1f errors)\n", q(need, .99), q(need, .999), q(need, 1), q(ratio, 1));
        std::vector<double> one(P); for (int p = 0; p < P; ++p) one[p] = sqrt(se[p]/R - pow(em[p]/R, 2));
        printf("   error of one state: least %.2f median %.2f most %.2f\n", q(one, 0), q(one, .5), q(one, 1));
        for (double m : {3., 4., 5., 6., 8.}) {
            double sum = 0; int lost = 0; for (int b = 0; b < (R + 31)/32; ++b) for (int p = 0; p < P; ++p) sum += blocks[size_t(b)*P + p] >= top[p] - m;
            for (int p = 0; p < P; ++p) lost += need[p] > m;
            printf("   margin %.0f: loses %d of %d best tokens, rereads %.2f%% of the blocks on average\n", m, lost, P, 100*sum/P/((R + 31)/32));
        }
        for (double m : {1., 1.5, 2.}) {
            const double margin = m*q(ratio, 1); std::vector<double> hit(P);
            for (int b = 0; b < (R + 31)/32; ++b) for (int p = 0; p < P; ++p) hit[p] += blocks[size_t(b)*P + p] >= top[p] - margin*sqrt(se[p]/R - pow(em[p]/R, 2));
            printf("   keeping %.1f x the worst: blocks to reread, median %.0f, 99%% %.0f, worst %.0f of %d\n", m, q(hit, .5), q(hit, .99), q(hit, 1), (R + 31)/32);
        }
        fflush(stdout);
    }
}
