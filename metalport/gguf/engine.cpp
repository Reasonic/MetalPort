// MetalPort's single-sequence greedy executor. We use the pinned b13044 ABI
// for model loading, tokenization and graph evaluation, without llama-server.
#include "chat.h"
#include "gguf.h"
#include "ggml-cpu.h"
#include "nlohmann/json.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <list>
#include <stdexcept>
#include <sys/resource.h>
#include <unordered_map>

namespace {
using Json = nlohmann::json;
using Ids = std::vector<llama_token>;
using Clock = std::chrono::steady_clock;

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

struct Digest {
    std::vector<std::string> rows;
    CC_SHA256_CTX state;
    Digest() { CC_SHA256_Init(&state); }
    void add(const float * data, size_t n) {
        CC_SHA256_Update(&state, data, static_cast<CC_LONG>(n * sizeof(float)));
#ifdef MP_ENGINE_DIAGNOSTICS
        Digest copy;
        copy.state=state;
        rows.push_back(copy.finish());
#endif
    }
    std::string finish() {
        unsigned char out[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(out, &state);
        std::ostringstream s;
        for (auto byte : out) s << std::hex << std::setw(2) << std::setfill('0') << int(byte);
        return s.str();
    }
};

struct Context {
    llama_sampler_ptr greedy;
    llama_context_ptr ctx;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};

    void init(llama_model * model, llama_context_params params, bool gpu = false) {
        llama_sampler_seq_config config{};
        if (gpu) {
            greedy.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
            llama_sampler_chain_add(greedy.get(), llama_sampler_init_greedy());
            config.sampler = greedy.get();
            params.samplers = &config;
            params.n_samplers = 1;
        }
        ctx.reset(llama_init_from_model(model, params));
        check(bool(ctx), "context creation failed");
        batch.reset(llama_batch_ext_init(ctx.get()));
        check(bool(batch), "batch allocation failed");
    }

    llama_memory_t memory() const { return llama_get_memory(ctx.get()); }
    void clear() {
        llama_synchronize(ctx.get());
        llama_memory_clear(memory(), true);
    }
    void trim(int pos) {
        check(llama_memory_seq_rm(memory(), 0, pos, -1), "rollback unsupported");
        check(llama_memory_seq_pos_max(memory(), 0) == pos - 1, "invalid rollback position");
    }
    void submit(const llama_token * ids, int pos, int count, int outputs,
                const float * initial = nullptr, const float * states = nullptr, size_t dim = 0) {
        auto * b = batch.get();
        llama_batch_ext_clear(b);
        for (int i = 0; i < count; ++i) {
            llama_pos p = pos + i;
            check(llama_batch_ext_add_token(b, 0, ids[i]) == i &&
                  llama_batch_ext_set_pos(b, i, &p) &&
                  llama_batch_ext_set_output_logits(b, i, i >= count - outputs), "invalid batch");
            if (initial) {
                const float * row = i ? states + (i - 1)*dim : initial;
                check(llama_batch_ext_set_embd_state(b, i, {row, 1, dim}), "draft state rejected");
            }
        }
        check(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b) == 0, "graph execution failed");
    }

    int choose(int row, int vocab, Digest * digest = nullptr) {
        if (greedy) {
            check(!digest,"score audits require host selection");
            auto id = llama_get_sampled_token_ith(ctx.get(),row);
            if (id >= 0 && id < vocab) return id;
        }
        auto * logits = llama_get_logits_ith(ctx.get(), row);
        check(logits, "missing scores");
        if (digest) digest->add(logits, vocab);
        float top = -INFINITY;
        int best = -1;
        for (int i = 0; i < vocab; ++i) {
            if (logits[i] > top) {
                best = i;
                top = logits[i];
            } else if (std::isnan(logits[i])) throw std::runtime_error("invalid score");
        }
        check(best >= 0 && std::isfinite(top), "no valid token");
        return best;
    }
};

// An optional model plugin predicts a prefix. Only the generic target
// loop can select output tokens. Proposals leave no uncommitted state.
struct ProposalSource {
    virtual ~ProposalSource() = default;
    virtual void reset(bool enabled) = 0;
    virtual double prefill(const Ids & input,int pos,int end) = 0;
    virtual Ids propose(const Ids & history,int pos,int depth) = 0;
    virtual void commit(const llama_token * tokens,int pos,int count) = 0;
};

// Index only the current prompt and *committed* output. Check actual token
// equality, even on a hash collision. Bound the search on repetitive inputs.
struct Lookup final : ProposalSource {
    // The index is request-local. Only committed IDs can enter it, so there
    // is no speculative state to discard on a failed guess.
    void reset(bool) override {}
    double prefill(const Ids &, int, int) override { return 0; }
    void commit(const llama_token *, int, int) override {}

    std::unordered_map<uint64_t, int> last;
    std::vector<int> prior;
    static uint64_t key(const Ids & ids, int i) {
        return uint64_t(uint32_t(ids[i-1])) << 32 | uint32_t(ids[i]);
    }
    Ids propose(const Ids & history, int, int limit) override {
        int n = int(history.size());
        for (int i = int(prior.size()); i < n; ++i) {
            int prev = -1;
            if (i > 0) {
                auto pair = key(history, i);
                auto it = last.find(pair);
                if (it != last.end()) prev = it->second;
                last[pair] = i;
            }
            prior.push_back(prev);
        }
        int best = 2, at = 0, probes = 0;
        for (int i = prior.back(); i >= 2 && probes++ < 64; i = prior[i]) {
            int k = 2;
            while (k <= i && k < 32 && history[i-k] == history[n-1-k]) ++k;
            if (k > best) { best = k; at = i+1; }
        }
        if (!at) return {};
        return Ids(history.begin()+at, history.begin()+std::min(n,at+limit));
    }
};

struct Snapshot {
    std::vector<int> boundaries;
    Ids prefix;
    int first = -1;
    bool audited = false;
    Digest digest;
    std::vector<uint8_t> data;
    size_t bytes() const {
        return data.capacity()+prefix.capacity()*sizeof(llama_token)+boundaries.capacity()*sizeof(int);
    }
    int restore(Context & target, const Ids & ids, const std::vector<int> & ends,bool audit) {
        int n = int(prefix.size());
        if (!n || n > int(ids.size()) || (n==int(ids.size()) && (first<0 || (audit && !audited))) || !std::equal(boundaries.begin(),boundaries.end(),ends.begin(),std::upper_bound(ends.begin(),ends.end(),n)) ||
            !std::equal(prefix.begin(), prefix.end(), ids.begin())) return 0;
        if (llama_state_seq_set_data(target.ctx.get(), data.data(), data.size(), 0) == data.size() &&
            llama_memory_seq_pos_max(target.memory(), 0) == n-1) return n;
        target.clear();
        *this = Snapshot{};
        return 0;
    }
};

// A prefix belongs to one worker, model and context configuration. Never
// serialize to disk or share across sessions. Keep whole checkpoints only.
struct PrefixCache {
    std::list<Snapshot> entries;
    size_t bytes() const {
        size_t n=0;
        for (auto & snapshot : entries) n+=snapshot.bytes();
        return n;
    }
    void trim(size_t budget) {
        while (!entries.empty() && bytes()>budget) entries.pop_back();
    }
    Snapshot * restore(Context & target, const Ids & ids, const std::vector<int> & ends,bool audit) {
        // Prefer the most reusable prefix. Snapshot::restore also checks
        // boundaries, so token equality alone never changes batch shapes.
        std::vector<std::list<Snapshot>::iterator> eligible;
        for (auto i=entries.begin(); i!=entries.end(); ++i) eligible.push_back(i);
        std::stable_sort(eligible.begin(),eligible.end(),[](auto x,auto y){
            return x->prefix.size()>y->prefix.size();
        });
        for (auto i:eligible) {
            if (i->restore(target,ids,ends,audit)) {
                entries.splice(entries.begin(),entries,i);
                return &entries.front();
            }
        }
        return nullptr;
    }
    void save(Context & target, const Ids & ids, int pos, size_t budget, const std::vector<int> & ends,
              int first=-1, const Digest * scores=nullptr) {
        auto * ctx=target.ctx.get();
        size_t n=llama_state_seq_get_size(ctx,0);
        size_t need=n+pos*sizeof(llama_token)+ends.size()*sizeof(int);
        if (!n || need>budget) return;
        while (entries.size()>=4) entries.pop_back();
        trim(budget-need);
        Snapshot snap;
        snap.data.resize(n);
        if (llama_state_seq_get_data(ctx,snap.data.data(),n,0)!=n) return;
        snap.prefix.assign(ids.begin(),ids.begin()+pos);
        snap.boundaries.assign(ends.begin(),std::upper_bound(ends.begin(),ends.end(),pos));
        snap.first=first;
        if (scores) { snap.audited=true; snap.digest=*scores; }
        entries.push_front(std::move(snap));
        trim(budget);
    }
};

#include "engine_plugins.h"

struct Runtime {
    llama_model_ptr model;
    common_chat_templates_ptr chat;
    Context target;
    std::unique_ptr<ProposalSource> plugin;
    PrefixCache cache;
    const llama_vocab * vocab;
    int size, capacity, max_depth;
    bool hybrid, mtp;
    std::string arch;

    std::string meta(const std::string & name) {
        char buf[256];
        int len = llama_model_meta_val_str(model.get(), name.c_str(), buf, sizeof(buf));
        return len > 0 && len < int(sizeof(buf)) ? std::string(buf,len) : "";
    }

    Runtime(const char * path, int context, int depth, const std::string & name): capacity(context), max_depth(depth) {
        check(depth >= 0 && depth <= 7 && context > 1, "invalid engine settings");
        llama_model_tensor_buft_override placement[] = {
            {"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr,nullptr}};
        auto params = llama_model_default_params();
        params.n_gpu_layers = 99;
        params.load_mode = LLAMA_LOAD_MODE_MMAP;
        params.lazy_mode = LLAMA_LAZY_MODE_ON;
        params.tensor_buft_overrides = placement;
        params.load_mtp = accepts_plugin(name,path);
        model.reset(llama_model_load_from_file(path, params));
        check(bool(model), "failed to load GGUF model");
        auto * m = model.get();
        arch = meta("general.architecture");
        hybrid = llama_model_is_hybrid(m) || llama_model_is_recurrent(m);
        vocab = llama_model_get_vocab(m);
        size = llama_vocab_n_tokens(vocab);
        check(!llama_model_has_encoder(m) && llama_model_has_decoder(m), "requires a decoder-only model");
        auto cp = llama_context_default_params();
        cp.n_ctx = context;
        cp.n_batch = 4096;
        cp.n_ubatch = 2048;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_rs_seq = hybrid ? depth : 0;
        cp.kv_unified = false;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = std::max(depth+1,4);
        bool gpu = std::getenv("MP_ENGINE_GPU_SELECT") != nullptr;
        target.init(m, cp, gpu);
        if (hybrid) max_depth = std::min(depth, int(llama_n_rs_seq(target.ctx.get())));
        if (params.load_mtp && max_depth) plugin=make_plugin(name, target, m, cp, gpu);
        mtp = bool(plugin);
    }

    Ids tokenize(const Json & req) {
        if (req.contains("ids")) return req.at("ids").get<Ids>();
        if (!chat) chat = common_chat_templates_init(model.get(),"");
        check(bool(chat), "no chat template");
        common_chat_templates_inputs inputs;
        for (const auto & entry: req.at("messages")) {
            common_chat_msg msg;
            msg.role = entry.at("role").get<std::string>();
            msg.content = entry.at("content").get<std::string>();
            inputs.messages.push_back(std::move(msg));
        }
        return common_tokenize(vocab, common_chat_templates_apply(chat.get(),inputs).prompt.str(),false,true);
    }

    Json run(const Json & req);
};

void send(const Json & value) {
    std::cout << value.dump(-1,' ',false,Json::error_handler_t::replace) << std::endl;
}

Json Runtime::run(const Json & req) {
    auto started = Clock::now();
    Ids input = tokenize(req);
    int n = int(input.size()), limit = req.at("max_tokens");
#ifdef MP_ENGINE_DIAGNOSTICS
    Ids oracle=req.value("reference",Ids{});
    int reject=req.value("reject_at",0);
    check(oracle.empty() || int(oracle.size())==limit,"invalid diagnostic");
    for (auto tok:oracle) check(tok>=0 && tok<size,"invalid diagnostic id");
#endif
    if (n<=0 || limit<=0 || n>capacity-limit)
        return {{"invalid","prompt and output exceed context or empty input"}};
    for (int id: input) check(id >= 0 && id < size, "invalid input token");
    std::string mode = req.value("predictor","direct"), fallback;
    // Calibration belongs to this worker only. Separate length buckets and
    // repetitive inputs without inspecting model names or prompt contents.
    std::string workload;
    if (mode == "auto" || req.value("classify",false)) {
        const int start = std::max(1,n-512);
        std::unordered_map<uint64_t,int> seen;
        int repeats=0;
        for (int i=start;i<n;++i) repeats += seen[Lookup::key(input,i)]++ > 0;
        workload = std::to_string(int(std::log2(n))) + "/" +
                   std::to_string(int(std::log2(limit))) +
                   (repeats * 2 > n-start ? "/repeat" : "/general");
        if (mode == "auto") {
            mode = req.at("routes").value(workload,"direct");
            if (mode == "direct") fallback = "no qualified route for workload";
        }
    }
    bool automatic = mode == "adaptive", audit = req.value("audit",false);
    bool stream = req.value("stream",false), eos = req.value("stop_eos",true);
    int depth = req.value("depth",max_depth);
    check(depth >= 0 && depth <= 7, "invalid proposal depth");
    depth = std::min(max_depth,depth);
    if (automatic) mode = mtp && limit >= 512 ? "mtp" : "lookup";
    if (mode == "mtp" && !mtp) { mode = "direct"; fallback = "unsupported draft head"; }
    if (!depth || limit == 1) { mode = "direct"; fallback = "no speculation budget"; }
    check(mode == "direct" || mode == "mtp" || mode == "lookup", "unknown predictor");
    const bool head = mode == "mtp";
    const int cache_mb = req.value("cache_mb",0);
    check(cache_mb >= 0 && cache_mb <= 1024, "invalid cache limit");
    size_t cap = size_t(cache_mb) << 20;
    cache.trim(cap);
    if (plugin) plugin->reset(head);
    target.clear();
    // Preserve the stock hybrid server's checkpoint boundaries. Batch
    // changes can alter reductions at close decisions on long prompts.
    std::vector<int> ends;
    for (int i=0; i<n;) {
        int end = std::min(n,i+4096);
        if (hybrid) for (int off: {2052,4}) if (n-off > i) end = std::min(end,n-off);
        ends.push_back(end);
        i=end;
    }
    Snapshot * hit=cap && !head ? cache.restore(target,input,ends,audit) : nullptr;
    int cached=hit ? int(hit->prefix.size()) : 0;
    int pos = cached;
    int checkpoint = ends.size() > 1 ? ends[ends.size()-2] : 0;
    double replay_ms=0, draft_ms=0, target_ms=0, select_ms=0, rollback_ms=0;
    auto prefill = Clock::now();
    for (int end: ends) {
        if (end <= pos) continue;
        if (head) replay_ms+=plugin->prefill(input,pos,end);
        else target.submit(input.data()+pos,pos,end-pos,end==n);
        if (cap && !head && end == checkpoint) cache.save(target,input,end,cap,ends);
        pos=end;
    }
    Digest scores;
    Digest * digest = audit ? &scores : nullptr;
    int first;
    if (cached==n) {
        first=hit->first;
        if (audit) scores=hit->digest;
    } else {
        first=target.choose(-1,size,digest);
        if (cap && !head && !checkpoint) {
            cache.save(target,input,n,cap,ends,first,digest);
        }
    }
    double prompt_ms=ms(prefill), first_ms=ms(started);
    Ids history=input;
    Lookup lookup;
    ProposalSource * source = head ? plugin.get() : &lookup;
    std::string text;
    bool done = false, stopped = false;
    auto emit = [&](int id) {
        history.push_back(id);
        // The stock token list includes the terminal ID. It has no text.
        if (eos && llama_vocab_is_eog(vocab,id)) { stopped=done=true; return; }
        std::string piece = common_token_to_piece(vocab,id,false);
        text += piece;
        if (stream) send({{"bytes",std::vector<uint8_t>(piece.begin(),piece.end())},{"id",id}});
        done = int(history.size())-n >= limit;
    };
    auto decoding = Clock::now();
    emit(first);
    int proposed=0, accepted=0, rejected=0, widths[9]={};
    int cycles=0, window_tokens=0, window_guesses=0;
    double window_ms=0, best_cost=INFINITY;
    int budget = mode=="direct" ? 0 : depth;
    while (!done) {
        auto start = Clock::now();
        int width=std::min(budget,n+limit-int(history.size())-1);
        // b13044 pads a dense KV cache to 256 positions. Crossing a page
        // inside one block can select a different reduction for earlier rows.
        if (!hybrid) width = std::min(width, 255 - pos % 256);
        Ids guesses;
        if (width>0) guesses = source->propose(history,pos,width);
#ifdef MP_ENGINE_DIAGNOSTICS
        if (!oracle.empty()) {
            int offset=int(history.size())-n;
            guesses.assign(oracle.begin()+offset,oracle.begin()+offset+width);
            if (reject && cycles==0 && reject<=width) guesses[reject-1]=(guesses[reject-1]+1)%size;
        }
#endif
        int k = int(guesses.size());
        proposed+=k;
        widths[k+1]++;
        draft_ms+=ms(start);
        Ids block{history.back()};
        block.insert(block.end(),guesses.begin(),guesses.end());
        auto t=Clock::now();
        target.submit(block.data(),pos,k+1,k+1);
        llama_synchronize(target.ctx.get());
        target_ms+=ms(t);
        t=Clock::now();
        int kept = 0;
        for (int j=0; j<=k; ++j) {
            int id = target.choose(j,size,digest);
            ++kept;
            emit(id);
            if (j==k || id!=guesses[j] || done) break;
            ++accepted;
        }
        select_ms+=ms(t);
        t=Clock::now();
        if (kept < k+1) {
            target.trim(pos+kept);
            ++rejected;
        }
        rollback_ms+=ms(t);
        if (!done && budget>0) {
            t=Clock::now();
            source->commit(block.data(),pos,kept);
            replay_ms+=ms(t);
        }
        pos+=kept;
        ++cycles;
        // Compare cost per emitted token, including failed guesses and repair.
        // Once MTP stops we no longer maintain its history for this request.
        if (automatic && budget) {
            window_tokens+=kept;
            window_guesses+=k;
            window_ms+=ms(start);
            if (cycles%16==0) {
                double cost=window_ms/window_tokens;
                if (window_tokens<=18 || !window_guesses || cost>best_cost*1.20) budget/=2;
                else if (cost < best_cost && budget<depth) ++budget;
                best_cost=std::min(cost,best_cost);
                window_tokens=window_guesses=0;
                window_ms=0;
            }
        }
    }
    double decode_ms=ms(decoding);
    Json counts=Json::object();
    for (int i=1; i<=8; ++i) if (widths[i]) counts[std::to_string(i)] = widths[i];
    rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    double decode_n=double(history.size())-n-1;
    Json result = {
        {"text",text},{"input_ids",input},{"tokens",Ids(history.begin()+n,history.end())},
        {"finish_reason",stopped ? "stop" : "length"},
        {"stats",{
            {"workload",workload},{"predictor",mode},{"fallback",fallback},{"prompt_n",n},{"cache_n",cached},
            {"cache_bytes",cache.bytes()},
            {"draft_n",proposed},{"accepted_n",accepted},{"rejections",rejected},
            {"widths",counts},{"prompt_ends",ends},{"prompt_ms",prompt_ms},{"first_ms",first_ms},
            {"fresh_n",n-cached},{"predicted_n",history.size()-n},
            {"prompt_tps",!cached && prompt_ms>0 ? Json(1000.0*n/prompt_ms) : Json(nullptr)},
            {"decode_tps",decode_n>0 && decode_ms>0 ? Json(1000.0*decode_n/decode_ms) : Json(nullptr)},
            {"decode_ms",decode_ms},{"target_ms",target_ms},{"select_ms",select_ms},
            {"replay_ms",replay_ms},{"draft_ms",draft_ms},{"rollback_ms",rollback_ms},
            {"peak_rss_bytes",usage.ru_maxrss},{"wall_ms",ms(started)}
        }}
    };
    if (audit) result["scores_sha256"]=scores.finish();
#ifdef MP_ENGINE_DIAGNOSTICS
    if (audit) result["rows"]=scores.rows;
#endif
    return result;
}
} // namespace

int main(int argc, char ** argv) try {
    check(argc==5,"expected model, context, depth and plugin name");
    llama_log_set([](ggml_log_level level,const char * text,void *) {
        if (level==GGML_LOG_LEVEL_WARN || level==GGML_LOG_LEVEL_ERROR) std::fputs(text,stderr);
    },nullptr);
    llama_backend_init();
    {
        auto t=Clock::now();
        Runtime runtime(argv[1],std::stoi(argv[2]),std::stoi(argv[3]),argv[4]);
        send({{"protocol",2},{"architecture",runtime.arch},{"hybrid",runtime.hybrid},
              {"experts",runtime.meta(runtime.arch+".expert_count")},{"vocab",runtime.size},
              {"plugin",runtime.plugin ? argv[4] : "none"},{"mtp",runtime.mtp},{"max_depth",runtime.max_depth},{"load_ms",ms(t)}});
        std::string line;
        while (std::getline(std::cin,line)) {
            auto req=Json::parse(line);
            if (req.value("reset",false)) {
                runtime.cache = PrefixCache{};
                runtime.target.clear();
                if (runtime.plugin) runtime.plugin->reset(false);
                send({{"reset",true}});
                continue;
            }
            send(runtime.run(req));
        }
    }
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    send({{"error",e.what()}});
    return 1;
}
