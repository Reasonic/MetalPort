// The target model alone: the time of checks of W rows on given text, and how far two builds agree. No draft model.
//   t_qwen4_check MODEL TEXT PROMPT SCORES WIDTH...
// Reads PROMPT tokens of TEXT, then checks the text's next tokens W rows at a time, 24 times for each width (MP_CHECKS), keeping all rows.
// SCORES is a file of raw logits (the first 6 checks of each width, or MP_KEEP): it is written if it does not exist, otherwise compared.
// "-" does neither. One width a run, and the same number of rows: then the file compares the same text checked in groups of another size.
// MP_ROUTES=1 counts the different experts per layer instead (slow, no times). MP_ROUTES=FILE also writes each layer's choice: rows, then 8 experts a row.
// MP_LOSSES=FILE writes the loss of each token.
#include "llama.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <mach/mach.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

static void need(bool ok, const char * what) { if (!ok) { fprintf(stderr, "%s\n", what); exit(1); } }
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static double footprint() {                                     // MB
    task_vm_info_data_t v; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &v, &n) == KERN_SUCCESS ? v.phys_footprint/1e6 : 0;
}
static std::map<int, std::pair<double, int>> routes;            // rows -> different experts, layers
static FILE * chosen = nullptr;
static double largest[2];                                       // of the experts' inputs, and of the values between gate/up and down
// What FP16 does to the values between gate/up and down when they are divided by a factor first: the error of each expert's 512 values relative to
// their length. Factor 0 stands for one factor for each expert, from its largest value.
static const int factors[] = {1, 16, 64, 128, 256, 1024, 0};
static std::vector<float> errors[7];
static double tiny[2], values;                                  // below 1/64, and below 1.5e-5: coarse and zero with a factor of 256
static void note(const float * x) {
    double length = 0, most = 0;
    for (int i = 0; i < 512; ++i) { const double a = std::abs(double(x[i])); length += a*a; most = std::max(most, a); tiny[0] += a && a < 1/64.; tiny[1] += a && a < 1.5e-5; values++; }
    if (length) for (int k = 0; k < 7; ++k) {
        const float f = factors[k] ? float(factors[k]) : std::exp2(std::ceil(std::log2(float(most)/256)));
        double off = 0;
        for (int i = 0; i < 512; ++i) { const double d = double(float(__fp16(x[i]/f))*f) - x[i]; off += d*d; }
        errors[k].push_back(float(std::sqrt(off/length)));
    }
}
static bool watch(ggml_tensor * t, bool ask, void *) {
    if (t->op != GGML_OP_MUL_MAT_ID) return ask ? false : true;
    if (ask) return true;
    const bool down = t->src[0]->ne[0] == 512;
    if (t->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(t->src[1])) {
        std::vector<float> x(ggml_nelements(t->src[1]));
        ggml_backend_tensor_get(t->src[1], x.data(), 0, x.size()*4);
        for (float v : x) largest[down] = std::max(largest[down], double(std::abs(v)));
        if (down) for (size_t i = 0; i < x.size(); i += 512) note(x.data() + i);
    }
    if (!down) return true;
    const auto * ids = t->src[2];
    std::vector<int32_t> v(ggml_nbytes(ids)/4);
    ggml_backend_tensor_get(ids, v.data(), 0, ggml_nbytes(ids));
    std::set<int> seen;
    for (int r = 0; r < ids->ne[1]; ++r) for (int k = 0; k < ids->ne[0]; ++k) seen.insert(v[r*ids->nb[1]/4 + k]);
    if (chosen && ids->ne[1] <= 8) {
        fprintf(chosen, "%d", (int) ids->ne[1]);
        for (int r = 0; r < ids->ne[1]; ++r) for (int k = 0; k < ids->ne[0]; ++k) fprintf(chosen, " %d", v[r*ids->nb[1]/4 + k]);
        fprintf(chosen, "\n");
    }
    auto & at = routes[(int) ids->ne[1]];
    at.first += seen.size(); at.second++;
    return true;
}

int main(int argc, char ** argv) {
    need(argc >= 6, "usage: t_qwen4_check MODEL TEXT PROMPT SCORES WIDTH...");
    std::ifstream file(argv[2]);
    std::string text((std::istreambuf_iterator<char>(file)), {});
    const int prompt = atoi(argv[3]);
    const std::string scores = argv[4];
    std::vector<int> widths;
    for (int i = 5; i < argc; ++i) widths.push_back(atoi(argv[i]));
    const int most = *std::max_element(widths.begin(), widths.end());
    llama_backend_init();
    llama_model_tensor_buft_override cpu[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON; mp.tensor_buft_overrides = cpu;
    auto * model = llama_model_load_from_file(argv[1], mp);
    need(model, "model failed to load");
    const auto * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> ids(text.size() + 8);
    const int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), ids.data(), (int) ids.size(), true, false);
    need(n > prompt + 8, "text too short");
    auto cp = llama_context_default_params();
    cp.n_ctx = 16384; cp.n_batch = 4096; cp.n_ubatch = 2048; cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.n_rs_seq = std::max(1, most - 1); cp.kv_unified = false;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = std::max(most, 4);
    const bool count = getenv("MP_ROUTES");
    if (count) cp.cb_eval = watch;
    if (count && std::string(getenv("MP_ROUTES")) != "1") { chosen = fopen(getenv("MP_ROUTES"), "w"); need(chosen, "cannot write the file of choices"); }
    auto * ctx = llama_init_from_model(model, cp);
    need(ctx, "context failed");
    auto * batch = llama_batch_ext_init(ctx);
    auto submit = [&](int from, int rows, bool all) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < rows; ++i) {
            llama_pos pos = from + i;
            const int at = llama_batch_ext_add_token(batch, 0, ids[pos]);
            llama_batch_ext_set_pos(batch, at, &pos);
            llama_batch_ext_set_output_logits(batch, at, all || i == rows-1);
        }
        need(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
    };
    submit(0, prompt, false);
    llama_synchronize(ctx);
    const bool keep = scores != "-", have = keep && std::ifstream(scores).good();
    std::fstream io;
    if (keep) io.open(scores, std::ios::binary | (have ? std::ios::in : std::ios::out));
    FILE * losses = getenv("MP_LOSSES") ? fopen(getenv("MP_LOSSES"), "w") : nullptr;      // the loss of each token, to compare builds token by token
    std::vector<std::vector<double>> total(widths.size()), sent(widths.size());
    std::vector<std::vector<float>> ref;
    int pos = prompt;
    struct Diff { double kl = 0, worst = 0; int same = 0, equal = 0, rows = 0; };
    std::vector<Diff> diff(widths.size());
    std::vector<double> nll(widths.size()); std::vector<int> seen(widths.size());
    const double before = footprint();
    const bool mixed = getenv("MP_MIXED");              // another width each time: every graph is built anew
    const int kept = getenv("MP_KEEP") ? atoi(getenv("MP_KEEP")) : 6, checks = getenv("MP_CHECKS") ? atoi(getenv("MP_CHECKS")) : 24, nw = (int) widths.size();
    for (int step = 0; step < checks*nw; ++step) {
        const int w = mixed ? step%nw : step/checks, round = mixed ? step/nw : step%checks;
        const int rows = widths[w];
        need(pos + rows + 1 < n, "text too short");
        if (getenv("MP_MARK")) fprintf(stderr, "MPCHECK %d %.3f\n", rows, now());
        const double t = now();
        submit(pos, rows, true);
        const double u = now();
        llama_synchronize(ctx);
        const double v = now();
        if (getenv("MP_MARK")) fprintf(stderr, "MPCHECK end %.3f\n", v);
        if (round >= 3) { total[w].push_back(v - t); sent[w].push_back(u - t); }
        for (int r = 0; r < rows; ++r) {
            const float * x = llama_get_logits_ith(ctx, r);
            need(x, "no logits");
            double top = *std::max_element(x, x + n_vocab), sum = 0;
            for (int i = 0; i < n_vocab; ++i) sum += std::exp(double(x[i]) - top);
            const double lost = top + std::log(sum) - double(x[ids[pos + r + 1]]);
            nll[w] += lost; seen[w]++;
            if (losses) fprintf(losses, "%.9g\n", lost);
            if (!keep || round >= kept) continue;
            if (!have) { io.write((const char *) x, n_vocab*4); continue; }
            std::vector<float> old(n_vocab);
            io.read((char *) old.data(), n_vocab*4);
            need(bool(io), "the file of scores has another length");
            const double old_top = *std::max_element(old.begin(), old.end());
            double old_sum = 0, kl = 0, far = 0;
            for (float y : old) old_sum += std::exp(double(y) - old_top);
            for (int i = 0; i < n_vocab; ++i) {
                const double a = double(old[i]) - old_top - std::log(old_sum), b = double(x[i]) - top - std::log(sum);
                kl += std::exp(a)*(a - b); far = std::max(far, std::abs(double(old[i]) - x[i]));
            }
            auto & d = diff[w];
            d.kl += kl; d.worst = std::max(d.worst, far); d.rows++;
            d.same += std::max_element(x, x + n_vocab) - x == std::max_element(old.begin(), old.end()) - old.begin();
            d.equal += far == 0;
        }
        pos += rows;
    }
    for (size_t w = 0; w < widths.size(); ++w) {
        auto mid = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size()/2]; };
        printf("rows %d: %.2f ms (%.2f to send), best %.2f, loss %.4f over %d", widths[w], mid(total[w]), mid(sent[w]),
               total[w].empty() ? 0 : *std::min_element(total[w].begin(), total[w].end()), nll[w]/std::max(1, seen[w]), seen[w]);
        if (have) printf(" | against the file: %d of %d rows bit-equal, %d the same best token, KL %.2e, largest difference %.3f",
                         diff[w].equal, diff[w].rows, diff[w].same, diff[w].kl/std::max(1, diff[w].rows), diff[w].worst);
        if (count) printf(" | %.1f different experts per layer", routes[widths[w]].first/std::max(1, routes[widths[w]].second));
        printf("\n");
    }
    if (count) printf("largest value: %.4g into the experts, %.4g between gate/up and down\n", largest[0], largest[1]);
    if (count && values) {
        printf("between gate/up and down: %.1f%% below 1/64, %.2f%% below 1.5e-5. FP16's error relative to an expert's values, half of them | 1 in 1000 | the worst:", 100*tiny[0]/values, 100*tiny[1]/values);
        for (int k = 0; k < 7; ++k) { auto & e = errors[k]; std::sort(e.begin(), e.end()); printf("  /%s %.1e %.1e %.1e", factors[k] ? std::to_string(factors[k]).c_str() : "own", e[e.size()/2], e[e.size() - 1 - e.size()/1000], e.back()); }
        printf("\n");
    }
    printf("memory %.0f MB before the checks, %.0f MB after\n", before, footprint());
    if (losses) fclose(losses);
    if (chosen) fclose(chosen);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
