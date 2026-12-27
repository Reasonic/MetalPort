// Offline replay of a DFlash2 draft along known token sequences.
// t_draft_replay TARGET.gguf DRAFT.gguf CONTEXT OUT.json IDS_FILE...
// An IDS_FILE is "prompt_n output_n id...". For every output position the draft
// proposes seven tokens from verified target features only. Nothing here can
// change the target's output, and no reference token reaches the draft early.
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now()-t).count(); }
static void check(bool ok, const std::string & what) { if (!ok) throw std::runtime_error(what); }

constexpr int BLOCK = 8, TOPK = 16, UB = 2048, STEP = 4;   // STEP: verified rows per batch, as in real generation

// Only the first hc_mixed of a layer is the input of its attention. The second feeds the experts.
struct Capture {
    std::set<std::string> want, done;
    std::map<std::string, std::vector<float>> rows;
    bool keep = false;
    static bool call(ggml_tensor * t, bool ask, void * self) {
        auto & c = *static_cast<Capture *>(self);
        const std::string name = t->name;
        if (!c.keep || !c.want.count(name)) return !ask;
        if (ask) return !c.done.count(name);
        if (c.done.insert(name).second) {
            check(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[2] == 1, "unexpected feature layout");
            auto & out = c.rows[name];
            const size_t n = out.size();
            out.resize(n + ggml_nelements(t));
            ggml_backend_tensor_get(t, out.data()+n, 0, ggml_nbytes(t));
        }
        return true;
    }
};

struct Side {
    llama_context * ctx = nullptr;
    llama_batch_ext * batch = nullptr;
    void init(llama_model * m, llama_context_params p) {
        ctx = llama_init_from_model(m, p);
        check(ctx, "context");
        batch = llama_batch_ext_init(ctx);
    }
    void run() { check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode"); }
    void clear() { llama_synchronize(ctx); llama_memory_clear(llama_get_memory(ctx), true); }
    void token(int id, llama_pos p, bool logits) {
        const int i = llama_batch_ext_add_token(batch, 0, id);
        check(i >= 0 && llama_batch_ext_set_pos(batch, i, &p) && llama_batch_ext_set_output_logits(batch, i, logits), "token");
    }
};

struct Draft : Side {
    int mask = 0, dim = 0;
    // rows: [count][5*2048], already gathered in layer order
    void inject(const float * rows, int wide, int pos, int count) {
        for (int a = 0; a < count; a += UB) {
            llama_batch_ext_clear(batch);
            for (int i = a; i < std::min(count, a+UB); ++i) {
                llama_pos p = pos+i;
                const int k = llama_batch_ext_add_embd(batch, 0, {rows + size_t(i)*wide, 1, size_t(wide)});
                check(k >= 0 && llama_batch_ext_set_pos(batch, k, &p) && llama_batch_ext_set_output_logits(batch, k, false), "feature row");
            }
            run();
        }
    }
    void drop(int pos) { check(llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1), "draft rollback"); }
    std::vector<float> chance;   // selector probability of each chosen token, given the previous choice
    std::vector<int> propose(int last, int pos, int depth) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i <= depth; ++i) token(i ? mask : last, pos+i, false);
        run();
        const float * lattice = llama_get_embeddings_nextn(ctx);
        check(lattice, "no lattice");
        std::vector<int> out;
        chance.clear();
        int from = 0;
        for (int i = 1; i <= depth; ++i) {
            const float * row = lattice + size_t(i)*dim, * s = row + TOPK + from*TOPK;
            from = int(std::max_element(s, s+TOPK) - s);
            double sum = 0;
            for (int k = 0; k < TOPK; ++k) sum += std::exp(double(s[k]-s[from]));
            chance.push_back(float(1/sum));
            out.push_back(int(row[from]));
        }
        return out;
    }
};

struct Stops {
    std::vector<Clock::time_point> at;
    static bool call(ggml_tensor * t, bool ask, void * self) {
        const bool stop = !std::strcmp(t->name, "result_norm") || !std::strcmp(t->name, "result_output");
        if (!ask && stop) static_cast<Stops *>(self)->at.push_back(Clock::now());
        return ask ? stop : true;
    }
};

static double median(std::vector<double> v) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[v.size()/2]; }

int main(int argc, char ** argv) try {
    check(argc >= 6, "usage");
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_WARN) std::fputs(s, stderr); }, nullptr);
    llama_backend_init();
    llama_model_tensor_buft_override placement[] = {{"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.tensor_buft_overrides = placement;
    auto * big = llama_model_load_from_file(argv[1], mp);
    check(big, "target model");
    mp.tensor_buft_overrides = nullptr;
    auto * small = llama_model_load_from_file(argv[2], mp);
    check(small, "draft model");
    check(llama_model_dflash_variant(small) == LLAMA_DFLASH_VARIANT_DFLASH2 && llama_model_dflash_selector_top_k(small) == TOPK, "not DFlash2");
    const int layers_n = llama_model_target_layer_ids_n(small);
    std::vector<int> layers(llama_model_target_layer_ids(small), llama_model_target_layer_ids(small)+layers_n);
    const int dim = llama_model_n_embd(big), wide = dim*layers_n, vocab = llama_vocab_n_tokens(llama_model_get_vocab(big));

    Capture cap;
    std::map<std::string, std::vector<std::string>> kinds;
    for (int l : layers) {
        kinds["mixed"].push_back("hc_mixed-"+std::to_string(l));
        kinds["mean"].push_back("layer_inp-"+std::to_string(l));
        kinds["shifted"].push_back("hc_mixed-"+std::to_string(l-1));
    }
    for (auto & k : kinds) cap.want.insert(k.second.begin(), k.second.end());

    auto cp = llama_context_default_params();
    cp.n_ctx = std::stoi(argv[3]);
    cp.n_batch = cp.n_ubatch = UB;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_unified = false;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 64;
    auto tp = cp;
    tp.cb_eval = Capture::call;
    tp.cb_eval_user_data = &cap;
    Side target;
    target.init(big, tp);
    for (int l : layers) llama_set_embeddings_layer_inp(target.ctx, l, true);
    cp.ctx_other = target.ctx;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = BLOCK;
    cp.swa_full = false;
    Draft draft;
    if (std::getenv("T_DRAFT_FULL")) cp.swa_full = true;
    draft.init(small, cp);
    Stops watch;
    Draft probe;
    cp.cb_eval = Stops::call;
    cp.cb_eval_user_data = &watch;
    probe.init(small, cp);
    for (Draft * d : {&draft, &probe}) {
        d->dim = dim;
        d->mask = llama_vocab_mask(llama_model_get_vocab(small));
        llama_set_embeddings_nextn(d->ctx, true, false);
        llama_set_causal_attn(d->ctx, true);
    }
    Json out = {{"layers", layers}, {"mask", draft.mask}, {"vocab", vocab}, {"files", Json::array()}};

    for (int f = 5; f < argc; ++f) {
        std::ifstream file(argv[f]);
        int n = 0, count = 0;
        file >> n >> count;
        std::vector<int> ids(n+count);
        for (int & id : ids) file >> id;
        check(bool(file) && n > 0 && count > 1, "ids file");
        const int from = std::max(0, n-2*UB);   // twice the window, to test that older rows are irrelevant
        target.clear();
        cap.rows.clear();
        int same = 0;
        for (int a = 0; a < n+count-1;) {
            int b = a >= n ? std::min(n+count-1, a+STEP) : std::min(n, a+UB);
            if (a < from) b = std::min(b, from);
            cap.keep = a >= from;
            cap.done.clear();
            llama_batch_ext_clear(target.batch);
            for (int i = a; i < b; ++i) target.token(ids[i], i, i >= n-1);
            target.run();
            llama_synchronize(target.ctx);
            for (int i = std::max(a, n-1); i < b; ++i) {
                const float * s = llama_get_logits_ith(target.ctx, i-a);
                same += int(std::max_element(s, s+vocab)-s) == ids[i+1];
            }
            a = b;
        }
        const int kept = n+count-1-from;
        Json row = {{"file", argv[f]}, {"prompt_n", n}, {"output_n", count}, {"target_agrees", same}, {"chains", Json::object()}};
        std::map<std::string, std::vector<float>> feats;
        for (auto & [kind, names] : kinds) {
            auto & x = feats[kind];
            x.resize(size_t(kept)*wide);
            for (int k = 0; k < layers_n; ++k) {
                auto & src = cap.rows[names[k]];
                check(src.size() == size_t(kept)*dim, "missing rows for "+names[k]+" "+std::to_string(src.size()));
                for (int i = 0; i < kept; ++i) std::memcpy(&x[size_t(i)*wide+size_t(k)*dim], &src[size_t(i)*dim], dim*sizeof(float));
            }
        }
        cap.rows.clear();
        auto start_at = [&](const std::vector<float> & x, int first, int shift = 0) {
            draft.clear();
            llama_synchronize(draft.ctx);
            auto t = Clock::now();
            draft.inject(&x[size_t(first-from)*wide], wide, first-shift, n-first);
            llama_synchronize(draft.ctx);
            return ms(t);
        };
        // mixed: every kept row. window: only the last 2,048 rows. The rest test the wiring.
        for (const std::string arm : {"window", "moved", "mean"}) {
            const auto & x = feats[feats.count(arm) ? arm : "mixed"];
            const int first = arm != "mean" ? std::max(from, n-UB) : arm == "half" ? std::max(from, n-UB/2) : arm == "last_only" ? n-1 : from;
            // Rotary positions are relative, so moving everything must not change a proposal except by rounding.
            const int shift = arm == "moved" ? first : 0;
            row["inject_ms"][arm] = start_at(x, first, shift);
            Json chains = Json::array(), chances = Json::array();
            for (int p = n; p < n+count-1; ++p) {
                chains.push_back(draft.propose(ids[p], p-shift, BLOCK-1));
                chances.push_back(draft.chance);
                draft.drop(p-shift);
                draft.inject(&x[size_t(p-from)*wide], wide, p-shift, 1);
            }
            row["chains"][arm] = chains;
            row["chances"][arm] = chances;
        }
        // Real greedy chains, to time each part. The host copy of the features is included.
        for (int depth = 3; depth < BLOCK; ++depth) {
            const auto & x = feats["mixed"];
            start_at(x, std::max(from, n-UB));
            std::vector<double> think, feed;
            int steps = 0, agree = 0, differ = 0;
            for (int p = n; p < n+count-1;) {
                const int room = std::min(depth, n+count-1-p);
                auto t = Clock::now();
                const auto guess = draft.propose(ids[p], p, depth);
                think.push_back(ms(t));
                const auto & full = row["chains"]["window"][p-n];
                for (int i = 0; i < depth; ++i) differ += full[i] != guess[i];
                int a = 0;
                while (a < room && guess[a] == ids[p+1+a]) ++a;
                const int used = std::min(a+1, n+count-1-p);
                draft.drop(p);
                t = Clock::now();
                draft.inject(&x[size_t(p-from)*wide], wide, p, used);
                llama_synchronize(draft.ctx);
                feed.push_back(ms(t));
                p += used;
                ++steps;
                agree += a;
            }
            row["timing"][std::to_string(depth)] = {{"steps", steps}, {"accepted", agree}, {"draft_ms", median(think)}, {"feed_ms", median(feed)},
                {"draft_total", std::accumulate(think.begin(), think.end(), 0.0)}, {"feed_total", std::accumulate(feed.begin(), feed.end(), 0.0)},
                {"differs_from_full_block", differ}};
        }
        // Where the draft's time goes. Two extra stops per pass, so the sum is slightly above the plain time.
        for (int depth : {3, 7}) {
            const auto & x = feats["mixed"];
            const int first = std::max(from, n-UB);
            probe.clear();
            probe.inject(&x[size_t(first-from)*wide], wide, first, n-first);
            llama_synchronize(probe.ctx);
            std::vector<double> part[3];
            for (int r = 0; r < 60; ++r) {
                watch.at.clear();
                auto t = Clock::now();
                probe.propose(ids[n], n, depth);
                const double all = ms(t);
                check(watch.at.size() == 2, "draft stops");
                part[0].push_back(std::chrono::duration<double, std::milli>(watch.at[0]-t).count());
                part[1].push_back(std::chrono::duration<double, std::milli>(watch.at[1]-watch.at[0]).count());
                part[2].push_back(all-part[0].back()-part[1].back());
                probe.drop(n);
            }
            row["split"][std::to_string(depth)] = {{"backbone_ms", median(part[0])}, {"head_ms", median(part[1])}, {"selector_ms", median(part[2])}};
        }
        std::printf("split %s\n", row["split"].dump().c_str());
        out["files"].push_back(row);
        std::printf("%s agrees %d/%d inject %s timing %s\n", argv[f], same, count, row["inject_ms"].dump().c_str(), row["timing"].dump().c_str());
        std::fflush(stdout);
    }
    std::ofstream(argv[4]) << out.dump();
    for (Side * side : {static_cast<Side *>(&draft), static_cast<Side *>(&probe), &target}) { llama_batch_ext_free(side->batch); llama_free(side->ctx); }
    llama_model_free(small);
    llama_model_free(big);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) { std::fprintf(stderr, "FAILED %s\n", e.what()); return 1; }
