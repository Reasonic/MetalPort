// MetalPort's single-sequence greedy executor. We use the pinned b13044 ABI
// for model loading, tokenization and graph evaluation, without llama-server.
#include "chat.h"
#include "gguf.h"
#include "sampling.h"
#include "unicode.h"
#include "ggml-cpu.h"
#include "nlohmann/json.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <new>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <list>
#include <dlfcn.h>
#include <poll.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <filesystem>
#include <random>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <sys/resource.h>
#include <unordered_map>

extern const std::vector<std::pair<std::string, ggml_tensor *>> &
    llama_internal_get_tensor_map(const llama_model *);
#ifdef MP_LOAD_Q8
// Validation-only b13044 worker. The model and its buffers live for this
// worker's lifetime. Only immutable weights are eligible for this layout.
extern "C" size_t mp_prepare_q8(const ggml_tensor *, size_t);
#endif

// llm_arch_from_string and llm_arch_supports_rs_rollback of the pinned libllama. They are exported but not in
// its public header. Bound by symbol name, because some builds include the header that defines the enum.
unsigned mp_arch_id(const std::string &)
    __asm__("__Z20llm_arch_from_stringRKNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE");
bool mp_arch_rolls_back(const unsigned &) __asm__("__Z29llm_arch_supports_rs_rollbackRK8llm_arch");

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
    const int * depths = nullptr;           // for a check with branches: how far each row is from the first one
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
        tidy = false;
        check(bool(ctx), "context creation failed");
        batch.reset(llama_batch_ext_init(ctx.get()));
        check(bool(batch), "batch allocation failed");
    }

    llama_memory_t memory() const { return llama_get_memory(ctx.get()); }
    bool tidy = false;
    // Zeros over all rows and states take 10 ms and more, and nothing reads them: old rows are hidden, and llama.cpp begins a text with
    // a state of zeros anyway. Where chats are kept, the next question would wait for that.
    bool zeros = true;
    void clear() {
        if (tidy) { tidy = false; return; }      // done after the last answer, and nothing has run since
        llama_synchronize(ctx.get());
        llama_memory_clear(memory(), zeros);
    }
    void wipe(bool on) {
        if (on && !zeros) tidy = false;
        zeros = on;
    }
    // Clear now what the next request would have to clear before its first token. Only for a context that is not used until then.
    void clear_ahead() {
        clear();
        tidy = true;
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
            llama_pos p = pos + (depths ? depths[i] : i);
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

    // The prompt up to end. Tokens that the answer probably begins with follow its last one in the same batch, each with scores.
    Ids ahead;
    void submit_prompt(const Ids & input, int pos, int end) {
        const bool last = end == int(input.size());
        if (!last || ahead.empty()) return submit(input.data()+pos,pos,end-pos,last);
        Ids block(input.begin()+pos,input.begin()+end);
        block.insert(block.end(),ahead.begin(),ahead.end());
        submit(block.data(),pos,int(block.size()),int(ahead.size())+1);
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
    virtual void clear_ahead() {}      // after an answer, see Context::clear_ahead
    virtual void wipe(bool) {}         // see Context::zeros
    // Stateful plugins opt in by providing a complete, worker-local checkpoint.
    virtual size_t checkpoint_size() { return 0; }
    virtual bool save_checkpoint(std::vector<uint8_t> &) { return false; }
    virtual bool load_checkpoint(const std::vector<uint8_t> &, int) { return false; }
    // For a request that goes on with the text of the last one, see chat_memory.h. resume(): the draft's memory stays, only what
    // belongs to one request starts again. save_mark(): what go_back() needs to return to this place, apart from the draft's own rows.
    virtual void resume() {}
    virtual bool save_mark(std::vector<uint8_t> &) { return true; }
    virtual bool go_back(const std::vector<uint8_t> &, int) { return false; }
    virtual bool joins() const { return false; }        // it can begin in the middle of a text, and go back to any place in it
    virtual double prefill(const Ids & input,int pos,int end) = 0;
    // A plugin that calls this once the last scores of the prompt are there, before its own work, lets the first token out sooner.
    // follow(): rows of that batch behind the prompt were kept, the first of them is at position pos and row first.
    std::function<void()> scored;
    // once: the last batch may give the first token and the draft's input in one pass. Its scores then differ in the last bits from those without a draft.
    virtual void read_once(bool) {}
    virtual bool follows() const { return false; }
    virtual void follow(int, int, int) {}
    virtual Ids propose(const Ids & history,int pos,int depth) = 0;
    virtual void commit(const llama_token * tokens,int pos,int count) = 0;
    // Guesses may branch: several for one position, each after a guess of its own. A request allows it or not. parents() then
    // names the guess before each guess of the last propose(), -1 for the last known token. Empty: every guess follows the one
    // before. commit_rows() names the rows of the check that were kept.
    virtual void branch(bool) {}
    virtual const std::vector<int> & parents() const { static const std::vector<int> chain; return chain; }
    virtual void commit_rows(const llama_token * tokens,int pos,const std::vector<int> & rows) { commit(tokens,pos,int(rows.size())); }
    virtual Json report() const { return nullptr; }
    // Depth of a request that names none. most is the limit of this worker.
    virtual int usual_depth(int most) const { return most; }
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
    int matched=0, endpoint=-1;
    bool corroborated(const Ids & history, const Ids & guess, int minimum) const {
        int n=int(history.size()), probes=0;
        for (int i=prior.back(); i>=minimum-1 && probes++<64; i=prior[i]) {
            if (i==endpoint || i+1+int(guess.size())>n) continue;
            if (std::equal(history.end()-minimum,history.end(),history.begin()+i+1-minimum) &&
                std::equal(guess.begin(),guess.end(),history.begin()+i+1)) return true;
        }
        return false;
    }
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
        matched=at ? best : 0;
        endpoint=at-1;
        if (!at) return {};
        return Ids(history.begin()+at, history.begin()+std::min(n,at+limit));
    }
};

#include "proposal_route.h"
#include "chat_memory.h"

struct Snapshot {
    std::vector<int> boundaries;
    Ids prefix;
    int first = -1;
    bool audited = false;
    Digest digest;
    std::vector<uint8_t> data, proposal;
    size_t bytes() const {
        return data.capacity()+proposal.capacity()+prefix.capacity()*sizeof(llama_token)+boundaries.capacity()*sizeof(int);
    }
    int restore(Context & target, ProposalSource * plugin, const Ids & ids, const std::vector<int> & ends,bool audit) {
        int n = int(prefix.size());
        // A checkpoint from direct generation or lookup lacks draft history. Direct generation does not need it.
        if ((plugin && proposal.empty()) || !n || n > int(ids.size())) return 0;
        if (n==int(ids.size()) && (first<0 || (audit && !audited))) return 0;
        if (!std::equal(boundaries.begin(),boundaries.end(),ends.begin(),std::upper_bound(ends.begin(),ends.end(),n)) ||
            !std::equal(prefix.begin(), prefix.end(), ids.begin())) return 0;
        if (llama_state_seq_set_data(target.ctx.get(), data.data(), data.size(), 0) == data.size() &&
            llama_memory_seq_pos_max(target.memory(), 0) == n-1 &&
            (!plugin || plugin->load_checkpoint(proposal,n))) return n;
        if (plugin) plugin->reset(true);
        target.clear();
        *this = Snapshot{};
        return 0;
    }
};

// A prefix belongs to one worker, model and context configuration. Never
// serialize to disk or share across sessions. Keep whole checkpoints only.
struct PrefixCache {
    std::list<Snapshot> entries;
    // A model with a sliding window saves no rows older than the window. The rest then moves to other places in the
    // cache, sums run in another order, and scores change in the last bits. So such a prefix is only kept on request.
    static bool keeps_scores(const Context & target, int pos) {
        const int window = llama_model_n_swa(llama_get_model(target.ctx.get()));
        return !window || pos <= window;
    }
    size_t bytes() const {
        size_t n=0;
        for (auto & snapshot : entries) n+=snapshot.bytes();
        return n;
    }
    void trim(size_t budget) {
        while (!entries.empty() && bytes()>budget) entries.pop_back();
    }
    Snapshot * restore(Context & target, ProposalSource * plugin, const Ids & ids, const std::vector<int> & ends,bool audit) {
        // Prefer the most reusable prefix. Snapshot::restore also checks
        // boundaries, so token equality alone never changes batch shapes.
        std::vector<std::list<Snapshot>::iterator> eligible;
        for (auto i=entries.begin(); i!=entries.end(); ++i) eligible.push_back(i);
        std::stable_sort(eligible.begin(),eligible.end(),[](auto x,auto y){
            return x->prefix.size()>y->prefix.size();
        });
        for (auto i:eligible) {
            if (i->restore(target,plugin,ids,ends,audit)) {
                entries.splice(entries.begin(),entries,i);
                return &entries.front();
            }
        }
        return nullptr;
    }
    void save(Context & target, ProposalSource * plugin, const Ids & ids, int pos, size_t budget, const std::vector<int> & ends,
              int first=-1, const Digest * scores=nullptr, bool rounded=false) {
        if (!rounded && !keeps_scores(target,pos)) return;
        auto * ctx=target.ctx.get();
        size_t n=llama_state_seq_get_size(ctx,0);
        if (!n || n>budget) return;
        size_t extra=plugin ? plugin->checkpoint_size() : 0;
        if (plugin && (!extra || extra>budget-n)) return;
        size_t need=n+extra+pos*sizeof(llama_token)+ends.size()*sizeof(int);
        if (need>budget) return;
        while (entries.size()>=4) entries.pop_back();
        trim(budget-need);
        Snapshot snap;
        snap.data.resize(n);
        if (llama_state_seq_get_data(ctx,snap.data.data(),n,0)!=n) return;
        if (plugin) {
            snap.proposal.resize(extra);
            if (!plugin->save_checkpoint(snap.proposal)) return;
        }
        snap.prefix.assign(ids.begin(),ids.begin()+pos);
        snap.boundaries.assign(ends.begin(),std::upper_bound(ends.begin(),ends.end(),pos));
        snap.first=first;
        if (scores) { snap.audited=true; snap.digest=*scores; }
        entries.push_front(std::move(snap));
        trim(budget);
    }
};

// Places the weights that the Metal library can keep in a smaller order. With none of them, the empty entry ends its list.
llama_model_tensor_buft_override smaller_weights(const char * path) {
    static const auto names = reinterpret_cast<const char * (*)(const char *)>(dlsym(RTLD_DEFAULT, "mp_compact_names"));
    static const auto type = reinterpret_cast<ggml_backend_buffer_type_t (*)()>(dlsym(RTLD_DEFAULT, "mp_compact_type"));
    const char * pattern = names && type ? names(path) : nullptr;
    return {pattern, pattern ? type() : nullptr};
}

#include "engine_plugins.h"

// Reasoning and answer in the raw text of a chat model, cut by the parser that llama.cpp makes for the chat template.
// The raw text and tokens stay as they are. Text the parser cannot read counts as answer, so nothing gets lost. Like
// in llama.cpp, that includes a header whose message never came.
struct Answer {
    bool active = false, failed = false;
    common_chat_parser_params format;
    std::set<llama_token> markup;       // special tokens the parser has to see
    common_chat_input input;
    std::string reasoning, content, unread;
    Clock::time_point rested;           // no partial reading before this time

    void start(common_chat_params & made, const llama_vocab * vocab) {
        active = true;
        format = common_chat_parser_params(made);
        format.parser = std::move(made.parser);
        format.generation_prompt = common_chat_input_tokenize(vocab,made.generation_prompt);
        common_params_sampling known;
        common_sampling_add_preserved_tokens(known,vocab,made.preserved_tokens);
        markup = known.preserved_tokens;
    }
    void add(const llama_vocab * vocab, int id, const std::string & text) {
        input.append(common_token_to_piece(vocab,id,markup.count(id)>0),id);
        unread += text;
    }
    // Reads everything so far and returns what is new. The parser holds back what could still become markup.
    // It always starts at the beginning. So partial readings rest for 20 times as long as the last one took:
    // they cost 5% of the time at most, however long the answer is, and text comes some milliseconds later.
    Json read(bool complete) {
        const size_t r = reasoning.size(), c = content.size();
        const auto now = Clock::now();
        if (!complete && (now < rested || !common_utf8_is_complete(input.text))) return Json::object();
        if (!failed) try {
            const auto msg = common_chat_parse(input,!complete,format);
            for (auto [had, now] : {std::pair(&reasoning,&msg.reasoning_content),std::pair(&content,&msg.content)}) {
                if (now->size() <= had->size()) continue;       // it may drop spaces at the end again
                check(!now->compare(0,had->size(),*had),"changed answer");
                *had = *now;
            }
            if (!reasoning.empty() || !content.empty()) unread.clear();
        } catch (const std::exception &) { failed = true; }
        if (failed || complete) { content += unread; unread.clear(); }
        Json fresh = Json::object();
        if (reasoning.size()>r) fresh["reasoning_content"] = reasoning.substr(r);
        if (content.size()>c) fresh["content"] = content.substr(c);
        rested = Clock::now() + 20*(Clock::now()-now);
        return fresh;
    }
};

// Why a check of 2 to 8 drafted rows is not known to give the score bits of direct generation, empty if it is.
// Metal multiplies few rows with other kernels than one row. The exact library sends the dense formats below
// through the one-row kernels, and Q4_K where that was tested. The engine looks into the library and passes
// MP_ENGINE_ROUTES=rows if it has these routes.
std::string unproven_drafting(const llama_model * model, const std::string & arch) {
    const char * given = std::getenv("MP_ENGINE_ROUTES");
    const std::string routes = given ? given : "";
    if (routes.find("rows") == std::string::npos) return "a library without one-row checks";
    // Whether the one-row route for Q4_K is on depends on chip, system and switches. The library knows.
    const auto part = reinterpret_cast<int (*)(const char *)>(dlsym(RTLD_DEFAULT,"mp_m2_on"));
    const bool q4 = part && part("Q4ROWS") == 1;
    // The exact build was tested with drafts of up to 7 tokens on Qwen4 UD-IQ4_XS. Its expert weights and its
    // one FP16 convolution count as proven for this architecture only.
    const bool qwen4 = arch == "qwen4exp";
    const auto & weights = llama_internal_get_tensor_map(model);
    const bool tied = std::none_of(weights.begin(),weights.end(),[](const auto & w) { return w.first == "output.weight"; });
    std::set<std::string> found;
    for (const auto & [name, t] : weights) {
        if (ggml_n_dims(t) < 2 || !name.compare(0,9,"per_layer") || (name == "token_embd.weight" && !tied)) continue;
        const auto type = t->type;
        bool good = type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_BF16 ||
                    type == GGML_TYPE_F32 || (type == GGML_TYPE_Q4_K && q4);
        std::string label = ggml_type_name(type);
        if (name.find("_exps") != std::string::npos) {
            good = qwen4 && (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K);
            label += " experts";
        } else if (qwen4 && name.find("ple_conv1d") != std::string::npos) good |= type == GGML_TYPE_F16;
        if (!good) found.insert(label);
    }
    std::string list;
    for (const auto & name : found) list += (list.empty() ? "" : ", ") + name;
    return list;
}

// A shorter beginning than this is not worth a batch of its own.
constexpr int OPENING_MIN = 32;
constexpr size_t CHATS_AUTO = SIZE_MAX, CHATS_BOUND = size_t(768) << 20;     // the most that kept chats take unless the user names a limit: more than 1 GB for the whole Mac is the user's choice
constexpr int FILE_MIN = 256;        // a file has to save at least so many tokens more than what is in memory
constexpr int AHEAD_REST = 100;       // ms without a request before the engine reads ahead
constexpr int AHEAD_MIN = 8;         // tokens of an answer that are worth it
constexpr int FORK_MIN = 256;        // shorter common beginnings of two chats are not worth a stop
// Exact mode stops the prompt only where this many tokens follow before the next stop. On an M2, up to 16 tokens
// changed the last bits of the scores, and 20 or more did not. Measured with Qwen3.5 0.8B Q4_K_M and Muse Glimmer
// IQ2_XXS only. validation/gguf/t_shared_prompt.py checks another model or chip.
constexpr int OPENING_REST = 32;
constexpr size_t STANDARD_MOST = 64u<<20;      // most memory for the template's own beginning
constexpr int EXACT_DEPTH = 7;      // most drafted tokens of one check in exact mode
constexpr int GREETING_KEY = 4, GREETING_MOST = 12;     // tokens at the end of a prompt that tell its kind, and the longest markup an answer is expected to begin with
// Direct requests for fewer tokens keep the rollback rows of an earlier speculative one. On an M2 the
// rows cost 1.1 ms per token with Qwen3.5 0.8B and 1.5 ms with 9B. Two new contexts, there and back, cost 40 and 89 ms.
constexpr int RELEASE_MIN = 64;

// GB in use on the graphics chip, and how many macOS recommends at most. In use never shows more than that.
Json gpu_memory() {
    size_t left = 0, most = 0;
    if (auto * d = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) ggml_backend_dev_memory(d,&left,&most);
    return {{"used",(most-left)/1e9},{"most",most/1e9}};
}

struct Runtime {
    llama_model_ptr model;
    common_chat_templates_ptr chat;
    Context target;
    std::unique_ptr<ProposalSource> plugin;
    PrefixCache cache, openings;        // whole prompts, and the beginnings that different chats share
    // The text that the chat template itself puts before the first user message. It is the same for every chat and holds nothing
    // of a user, so the worker reads it when it has nothing to do. standing: the request fields it is read with, null if it is off.
    PrefixCache standard;
    ChatMemory now;                     // the chat of the last request, for fast mode
    SavedChats others;                  // and those before it
    ChatFiles files;                    // only if the user gave a folder
    size_t chats_most = 0;              // memory for the copies, CHATS_AUTO: a share of what is left
    double copy_ms = 0;                 // what the last copy took
    Json copy_steps;                    // and where that went, see SavedChats::steps. faults: pages of memory it had to get, from the disk: disk_reads
    // Copies count as memory of the graphics chip, because both share it: more than macOS recommends would slow down everything.
    size_t chats_room() const {
        const Json gpu = gpu_memory();
        const double most = gpu.at("most"), left = most > 0 ? 1e9*std::max(0.,most-gpu.at("used").get<double>()) : 8.*(size_t(1) << 30);
        return chats_most == CHATS_AUTO ? std::min(CHATS_BOUND,size_t(left/2)) : std::min(chats_most,size_t(left));
    }
    // macOS says when memory gets short, also because of other programs. The copies go first, they only save time.
    int pressed = 0;                    // tests only
    int write_ms = 5000;                // so long nothing must come before chats are written to files
    bool tight() {
        int level = 1;
        size_t n = sizeof level;
        if (pressed) level = pressed;
        else if (sysctlbyname("kern.memorystatus_vm_pressure_level",&level,&n,nullptr,0)) level = 1;
        if (level < 2) return false;
        others = SavedChats{};
        return true;
    }
    // Also within a long request, where nobody else would notice it.
    Clock::time_point looked = Clock::now();
    int look_ms = 1000;
    void look() {
        if (others.list.empty() || ms(looked) < look_ms) return;
        looked = Clock::now();
        tight();
    }
    void keep() {
        if (!chats_most || now.ids.empty() || now.saved || tight()) return;
        const auto t = Clock::now();
        rusage before{}, after{};
        getrusage(RUSAGE_SELF,&before);
        const size_t room = chats_room();
        others.steps.assign(1,{"free_memory",ms(t)});
        others.save(target,plugin.get(),now,room-std::min(room,now.bytes()));
        copy_ms = ms(t);
        getrusage(RUSAGE_SELF,&after);
        copy_steps = {{"faults",after.ru_minflt-before.ru_minflt},{"disk_reads",after.ru_majflt-before.ru_majflt}};
        for (const auto & [step, took] : others.steps) copy_steps[step] = took;
    }
    // The copies and the marks of the chat in memory share one limit, at every moment.
    bool chat_space(size_t more) {
        const size_t room = chats_room(), need = now.bytes()+more;
        if (need <= room) others.make_room(room-need);
        return need <= room;
    }
    Json standing;
    Ids tried;                          // the last text that was read or refused
    std::map<Ids,std::pair<Ids,Ids>> greetings;     // last tokens of a chat prompt: the markup before the first text of the last two answers
    const llama_vocab * vocab;
    int size, capacity, max_depth;
    bool hybrid, mtp;
    // late: set while the context has no rollback rows although speculation may ask for them.
    // flexible: the rows can come and go.
    bool late = false, flexible = false, select_on_gpu = false;
    llama_context_params settings;
    std::string arch, unproven;

    std::string meta(const std::string & name) {
        char buf[256];
        int len = llama_model_meta_val_str(model.get(), name.c_str(), buf, sizeof(buf));
        return len > 0 && len < int(sizeof(buf)) ? std::string(buf,len) : "";
    }

    // Rollback rows slow down every recurrent step, also without speculation. The first
    // speculative request gets a new context with them. Direct scores are the same either way.
    void reserve_rollback() {
        if (!late) return;
        late = false;
        cache = PrefixCache{}; openings = PrefixCache{}; standard = PrefixCache{}; tried.clear(); now.forget(); others = SavedChats{};   // saved from the other memory layout
        target.batch.reset();
        target.ctx.reset();      // release first, both may not fit
        settings.n_rs_seq = max_depth;
        target.init(model.get(), settings, select_on_gpu);
        check(int(llama_n_rs_seq(target.ctx.get())) == max_depth, "rollback unsupported");
    }
    // The way back, for a direct request that is long enough to pay for a new context. Saved whole prompts
    // stay useful for longer than that, so they keep the rows.
    void release_rollback() {
        if (!flexible || late || !cache.entries.empty()) return;
        late = true;
        openings = PrefixCache{}; standard = PrefixCache{}; tried.clear(); now.forget(); others = SavedChats{};
        target.batch.reset();
        target.ctx.reset();
        settings.n_rs_seq = 0;
        target.init(model.get(), settings, select_on_gpu);
    }

    Runtime(const char * path, int context, int depth, const std::string & name): capacity(context), max_depth(depth) {
        check(depth >= 0 && depth <= 15 && context > 1, "invalid engine settings");
        const bool separate = separate_draft(name);
        llama_model_tensor_buft_override placement[] = {
            {"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, smaller_weights(path), {nullptr,nullptr}};
        const bool copied = placement[1].pattern;           // then a mapped file would only take memory
        auto params = llama_model_default_params();
        params.n_gpu_layers = 99;
        params.load_mode = copied ? LLAMA_LOAD_MODE_DIRECT_IO : LLAMA_LOAD_MODE_MMAP;
        params.lazy_mode = LLAMA_LAZY_MODE_ON;
        params.tensor_buft_overrides = placement;
        params.load_mtp = accepts_plugin(name,path);
        model.reset(llama_model_load_from_file(path, params));
        check(bool(model), "failed to load GGUF model");
        auto * m = model.get();
#ifdef MP_LOAD_Q8
        if (std::getenv("MP_LOAD_PLANES")) {
            auto start=Clock::now();
            size_t bytes=0, matrices=0;
            constexpr size_t cap=128u<<20;
            for (const auto & entry : llama_internal_get_tensor_map(m)) {
                size_t added=mp_prepare_q8(entry.second,cap-bytes);
                if (added) { ++matrices; bytes+=added; }
            }
            if (std::getenv("MP_TRACE_VERIFY"))
                std::fprintf(stderr,"MP_PACK %zu %zu %.3f\n",matrices,bytes,ms(start));
        }
#endif
        arch = meta("general.architecture");
        hybrid = llama_model_is_hybrid(m) || llama_model_is_recurrent(m);
        // Every row a recurrent model may take back costs memory and time in each step.
        if (hybrid) max_depth = depth = useful_depth(name, depth);
        vocab = llama_model_get_vocab(m);
        size = llama_vocab_n_tokens(vocab);
        check(!llama_model_has_encoder(m) && llama_model_has_decoder(m), "requires a decoder-only model");
        auto cp = llama_context_default_params();
        cp.n_ctx = context;
        cp.n_batch = 4096;
        cp.n_ubatch = 2048;
        // With the Neural Engine, Muse prompts are read in pieces of 1,024 tokens, and only three or four of them keep every unit busy.
        if (std::getenv("MP_SHARE") && arch == "muse-glimmer") cp.n_ubatch = 4096;
        if (const char * rows = std::getenv("MP_ENGINE_BATCH")) cp.n_batch = cp.n_ubatch = std::clamp(std::atoi(rows),32,4096);
        cp.n_threads = cp.n_threads_batch = 4;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        // Qwen4 keeps its rows: its kernels were only measured with them.
        late = hybrid && depth && !params.load_mtp && !separate && arch != "qwen4exp" &&
               mp_arch_rolls_back(mp_arch_id(arch));
        flexible = late;
        cp.n_rs_seq = hybrid && !late ? depth : 0;
        cp.kv_unified = false;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = std::max(depth+1,4);
        bool gpu = std::getenv("MP_ENGINE_GPU_SELECT") != nullptr;
        settings = cp;
        select_on_gpu = gpu;
        target.init(m, cp, gpu);
        if (hybrid && !late) max_depth = std::min(depth, int(llama_n_rs_seq(target.ctx.get())));
        if ((params.load_mtp || separate) && max_depth) plugin=make_plugin(name, target, m, cp, gpu);
        mtp = bool(plugin);
        unproven = unproven_drafting(m,arch);
    }

    // answer: set up when the request wants reasoning and answer apart.
    // opening: how many tokens come before the first user message, 0 if unknown.
    Ids tokenize(const Json & req, Answer & answer, int & opening) {
        opening = req.value("opening",0);
        if (req.contains("ids")) return req.at("ids").get<Ids>();
        if (!chat) chat = common_chat_templates_init(model.get(),"");
        check(bool(chat), "no chat template");
        common_chat_templates_inputs inputs;
        for (const auto & entry: req.at("messages")) {
            common_chat_msg msg;
            msg.role = entry.at("role").get<std::string>();
            msg.content = entry.at("content").get<std::string>();
            msg.reasoning_content = entry.value("reasoning_content","");
            inputs.messages.push_back(std::move(msg));
        }
        const std::string wish = req.value("reasoning","raw");
        check(wish == "raw" || wish == "auto" || wish == "split","invalid reasoning option");
        if (wish != "raw") inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        auto made = common_chat_templates_apply(chat.get(),inputs);
        // auto: only formats that have reasoning. split: also reads the answers of all others, like llama.cpp's server.
        if (wish == "split" || (wish == "auto" && made.supports_thinking)) answer.start(made,vocab);
        Ids ids = common_tokenize(vocab, made.prompt.str(),true,true);
        opening = 0;
        made.message_delimiters.tokenize(vocab);
        for (const auto & span : made.message_delimiters.split(ids).spans)
            if (span.role == COMMON_CHAT_ROLE_USER) { opening = int(span.pos); break; }
        return ids;
    }

    Json run(const Json & req);
    void prepare();
    Json told;                          // the last request with its answer, until read_ahead() has used it
    int ahead_part = 0;                 // tokens of one batch of it: a request of another chat waits for one
    int ahead_n = 0;                    // tokens that it read, and how long that took, for the next report
    double ahead_ms = 0;
    template <class F> void read_ahead(F stop);
    // Whether the prompt starts with the prepared text, up to the first user message.
    bool prepared(const Ids & input, int opening, bool head) const {
        return std::any_of(standard.entries.begin(),standard.entries.end(),[&](const Snapshot & s) {
            return int(s.prefix.size())==opening && opening<int(input.size()) && !(head && s.proposal.empty()) &&
                   std::equal(s.prefix.begin(),s.prefix.end(),input.begin());
        });
    }
};

// llama.cpp plans the memory of its graphs anew when a setting changes. For Qwen4 that takes about 40 ms on an M5, inside the next
// prompt or step, and only its log tells. A second question of the same kind should need none.
struct { int count = 0; double ms = 0; } plans;

void send(const Json & value) {
    std::cout << value.dump(-1,' ',false,Json::error_handler_t::replace) << std::endl;
}

// Reads the template's own beginning, unless that is done. Templates may hold the date, so this is asked again from time to time.
// It reads the same batch that a request with a stop after the beginning would read, so the scores are the same either way.
void Runtime::prepare() {
    const bool rounded = standing.value("rounded",false), head = mtp && standing.value("predictor","direct") == "mtp";
    Ids ids;
    int opening = 0;
    try {
        Answer answer;
        Json ask = standing;
        Json message = {{"role","user"},{"content","x"}};
        ask["messages"] = Json::array();
        ask["messages"].push_back(message);
        ids = tokenize(ask,answer,opening);
    } catch (const std::exception &) { opening = 0; }       // no template, or one that wants other messages
    if (hybrid || opening<OPENING_MIN || opening>=int(ids.size()) || opening>int(settings.n_batch) ||
        (!rounded && !PrefixCache::keeps_scores(target,opening))) {
        standard = PrefixCache{};
        standing = nullptr;
        return;
    }
    ids.resize(opening+1);
    if (ids == tried) return;
    keep();             // reading it clears the memory
    now.forget();
    tried = ids;
    standard = PrefixCache{};
    // Exact mode stops earlier before a very short message.
    for (int stop : {opening,rounded ? 0 : opening-OPENING_REST}) {
        if (stop<OPENING_MIN) continue;
        target.clear();
        if (plugin) plugin->reset(head);
        if (head) plugin->prefill(ids,0,stop);
        else target.submit_prompt(ids,0,stop);
        llama_synchronize(target.ctx.get());
        standard.save(target,head ? plugin.get() : nullptr,ids,stop,STANDARD_MOST,{stop},-1,nullptr,rounded);
    }
}

// The next question of a chat repeats the last answer, often without its reasoning, so those tokens have to be read again. This does it
// before the question comes. What follows an answer is found by asking the template for two different next questions.
// It reads a few tokens at a time and ends when stop says that a request came. Off unless the user asks for it.
template <class F> void Runtime::read_ahead(F stop) {
    if (told.is_null() || !chats_most || now.ids.empty()) return;
    const Json ask = std::exchange(told,nullptr);
    Ids ids;
    int end = 0;
    try {
        for (const char * next : {"x","1 y"}) {
            Answer answer;
            int opening = 0;
            Json req = ask;
            Json message = {{"role","user"},{"content",next}};
            req["messages"].push_back(message);
            const Ids made = tokenize(req,answer,opening);
            end = ids.empty() ? int(made.size()) : int(std::mismatch(ids.begin(),ids.end(),made.begin(),made.end()).first-ids.begin());
            ids = made;
        }
    } catch (const std::exception &) { return; }        // a template that wants other messages
    ids.resize(std::min<size_t>(ids.size(),end+1));     // one more, so that the last batch has no scores
    if (end >= int(ids.size()) || end >= capacity) return;
    ProposalSource * draft = now.drafted ? plugin.get() : nullptr;
    const int from = now.shared(ids,now.salt,!draft || draft->joins());
    if (end-from < AHEAD_MIN || !now.goes_on(from)) return;
    const auto reading = Clock::now();
    const std::string salt = now.salt;
    int pos = now.resume(target,draft,hybrid,ids);
    for (; pos && pos<end && !stop();) {
        const int to = std::min(end,pos+ahead_part);
        if (draft) draft->prefill(ids,pos,to);
        else target.submit_prompt(ids,pos,to);
        llama_synchronize(target.ctx.get());
        now.ids.insert(now.ids.end(),ids.begin()+pos,ids.begin()+to);
        ahead_n += to-pos;
        pos = to;
    }
    if (!pos) { target.clear(); return; }
    now.measure(target,hybrid);
    now.salt = salt;
    now.saved = false;
    ahead_ms += ms(reading);
}

Json Runtime::run(const Json & req) {
    auto started = Clock::now();
    const auto planned = plans;
    Answer answer;
    int opening = 0;
    Ids input = tokenize(req,answer,opening);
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
    int depth = req.value("depth",plugin && mode != "lookup" ? plugin->usual_depth(max_depth) : max_depth);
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
            if (req.contains("route_depths"))
                depth=std::min(depth,req.at("route_depths").value(workload,depth));
            if (mode == "direct") fallback = "no qualified route for workload";
        }
    }
    bool automatic = mode == "adaptive", audit = req.value("audit",false);
    bool stream = req.value("stream",false), eos = req.value("stop_eos",true);
    check(depth >= 0 && depth <= 15, "invalid proposal depth");
    depth = std::min(max_depth,depth);
    if (automatic) mode = mtp && limit >= 512 ? "mtp" : "lookup";
    if (mode == "mtp" && !mtp) { mode = "direct"; fallback = "unsupported draft head"; }
    if (!depth || limit == 1) { mode = "direct"; fallback = "no speculation budget"; }
    if (req.value("exact",false) && mode != "direct") {
        depth = std::min(depth,EXACT_DEPTH);
        if (!unproven.empty()) { mode = "direct"; fallback = "exact scores are not proven for drafting with " + unproven; }
    }
    check(mode == "direct" || mode == "mtp" || mode == "lookup", "unknown predictor");
    const bool head = mode == "mtp";
    const auto arranging = Clock::now();
    if (mode != "direct") reserve_rollback();
    ProposalRoute route(req);
    const int cache_mb = req.value("cache_mb",0), shared_mb = req.value("shared_mb",0);
    check(cache_mb >= 0 && cache_mb <= 1024 && shared_mb >= 0 && shared_mb <= 1024, "invalid cache limit");
    const size_t cap = size_t(cache_mb) << 20, shared_cap = size_t(shared_mb) << 20;
    cache.trim(cap);
    openings.trim(shared_cap);
    if (mode == "direct" && limit >= req.value("release_n",RELEASE_MIN)) release_rollback();
    const double context_ms = ms(arranging);
    // Fast mode goes on from the chat in memory as far as the new prompt repeats it. The batches are then others than for a new chat.
    const bool rounded = req.value("rounded",false);     // scores may change in the last bits
    const bool chats = rounded && req.value("chats_mb",0) && !cap && !audit && mode != "lookup";
    const std::string salt = req.value("cache_salt","");
    target.wipe(!chats);
    if (plugin) plugin->wipe(!chats);
    told = nullptr;
    const int read_before = std::exchange(ahead_n,0);
    const double read_ms = std::exchange(ahead_ms,0);
    chats_most = rounded ? req.value("chats_mb",0) < 0 ? CHATS_AUTO : size_t(req.value("chats_mb",0)) << 20 : 0;
    if (!chats_most) others = SavedChats{};
    if (!chats) keep();
    const auto resuming = Clock::now();
    int held = 0, fork = 0;
    double keep_ms = 0;
    bool switched = false, from_file = false;
    if (chats) {
        ProposalSource * draft = head ? plugin.get() : nullptr;
        const bool anywhere = !draft || draft->joins();
        fork = now.common(input,salt);
        for (const auto & c : others.list) fork = std::max(fork,c.chat.common(input,salt));
        // The prepared beginning is smaller than a chat, so it comes back faster.
        const int ready = std::max(prepared(input,opening,head) ? opening : 0,OPENING_MIN);
        int here = now.shared(input,salt,anywhere);
        if (here <= ready) here = 0;
        const auto other = others.find(input,salt,anywhere,std::max(here,ready));
        if (other == others.list.end() && here && !now.goes_on(here)) {
            keep();                             // another chat with the same beginning: it takes that from the memory
            keep_ms = ms(resuming);
        } else if (other != others.list.end() || !here) {
            const int from = other == others.list.end() ? 0 : other->chat.home;
            keep();                             // usually done already, after the last answer
            keep_ms = ms(resuming);
            // Making room may have taken the copy.
            const auto at = std::find_if(others.list.begin(),others.list.end(),[&](const auto & c) { return from && c.chat.home == from; });
            if (at != others.list.end()) {
                if (draft) draft->reset(true);
                switched = others.load(target,draft,now,at);
                if (!switched) now.forget();
            } else now.forget();
        }
        if (const auto file = files.find(input,salt,anywhere,std::max(ready,now.shared(input,salt,anywhere))+FILE_MIN); file != files.list.end()) {
            SavedChats::Copy copy;
            ChatFiles::File again;
            keep();
            if (!chat_space(file->bytes)) {}    // this prompt is read in full
            else if (files.read(file->name,again,&copy)) {
                others.list.push_front(std::move(copy));
                others.list.front().chat.home = ++others.last;
                if (draft) draft->reset(true);
                switched = from_file = others.load(target,draft,now,others.list.begin());
                if (!switched) now.forget();
            } else files.drop(file);
        }
        held = now.ids.empty() ? 0 : now.resume(target,draft,hybrid,input);
        if (!now.goes_on(held)) { now.home = 0; now.file.clear(); }     // and the copy stays that of the other chat
    }
    const double resume_ms = ms(resuming)-keep_ms;
    if (!held) {
        if (plugin) plugin->reset(head);
        target.clear();
        now.forget();
    } else if (plugin && !head) plugin->reset(false);
    // Preserve the stock hybrid server's checkpoint boundaries. Batch
    // changes can alter reductions at close decisions on long prompts.
    // Fast mode needs them only for a cache: without one, each stop is a pass over the model for nothing.
    // Two halves of Qwen4 read faster than a full batch and a short rest. Muse is read in pieces of 1,024 tokens: at 4,270 tokens
    // it lost 20% that way (M4 Max). Smaller batches (M5) would only give more passes.
    const bool halves = rounded && hybrid && int(settings.n_batch) >= 4096;
    std::vector<int> stops;
    if (hybrid && !rounded) stops = {2052,4};
    else if (hybrid && cap) stops = {4};       // other copies are made where the prompt stops anyway
    std::vector<int> ends;
    for (int i=0; i<n;) {
        int end = std::min(n,i+4096);
        for (int off: stops) if (n-off > i) end = std::min(end,n-off);
        if (halves && end < n && n-end < 512 && stops.empty()) end = i+(n-i+1)/2;
        ends.push_back(end);
        i=end;
    }
    ProposalSource * stateful = head ? plugin.get() : nullptr;
    if (held) ends = ChatMemory::pieces(held,n);
    if (const int most=int(settings.n_batch); most < 4096) {   // MP_ENGINE_BATCH
        std::vector<int> parts;
        int from=held;
        for (int end: ends) {
            while (end-from > most) parts.push_back(from+=most);
            parts.push_back(from=end);
        }
        ends.swap(parts);
    }
    int checkpoint = ends.size() > 1 ? ends[ends.size()-2] : 0;
    // The prompt always stops after the opening, also when nothing is saved yet. So a first chat and a
    // later one that restores the opening compute the same batches, and with them the same scores.
    if (held) opening=0;
    else if (!(shared_cap || prepared(input,opening,head)) || opening<OPENING_MIN || opening>=n || (!rounded && !PrefixCache::keeps_scores(target,opening))) opening=0;
    else if (auto at=std::lower_bound(ends.begin(),ends.end(),opening); *at != opening) {
        // A short message: stop earlier, at the same place for all of them, so they still share most of it.
        if (!rounded && *at-opening < OPENING_REST) opening-=OPENING_REST;
        at=std::lower_bound(ends.begin(),ends.end(),opening);
        const int before = at == ends.begin() ? 0 : at[-1];
        if (opening < OPENING_MIN || (!rounded && opening-before < OPENING_MIN)) opening=0;
        else if (*at != opening) ends.insert(at,opening);
    }
    // Two chats began with the same text, and it had to be read again. Probably more will, so it gets a mark.
    if (fork-held < FORK_MIN || fork >= n || fork <= opening) fork=0;
    else if (const auto at=std::lower_bound(ends.begin(),ends.end(),fork); *at != fork) ends.insert(at,fork);
    auto restoring=Clock::now();
    Snapshot * hit=cap ? cache.restore(target,stateful,input,ends,audit) : nullptr;
    if (!hit && opening) hit=standard.restore(target,stateful,input,ends,audit);
    if (!hit && opening) hit=openings.restore(target,stateful,input,ends,audit);
    double restore_ms=cap || opening ? ms(restoring) : 0, save_ms=0;
    int cached=hit ? int(hit->prefix.size()) : held;
    int pos = cached;
    double replay_ms=0, draft_ms=0, target_ms=0, select_ms=0, rollback_ms=0;
    Digest scores;
    Digest * digest = audit ? &scores : nullptr;
    Ids history=input;
    Lookup lookup;
    ProposalSource * source = head ? plugin.get() : &lookup;
    std::string text;
    bool done = false, stopped = false;
    int silent = -1;        // how many tokens of the answer came before its first text, once that is known
    auto emit = [&](int id) {
        history.push_back(id);
        const int made = int(history.size())-n;
        // The stock token list includes the terminal ID. It has no text.
        if (eos && llama_vocab_is_eog(vocab,id)) {
            if (answer.active) answer.add(vocab,id,"");
            stopped=done=true;
            return;
        }
        std::string piece = common_token_to_piece(vocab,id,false);
        text += piece;
        if (answer.active) answer.add(vocab,id,piece);
        Json parts = Json::object();
        if (answer.active && (stream || (silent<0 && made<=GREETING_MOST+1))) {
            if (made<=GREETING_MOST+1) answer.rested = {};
            parts = answer.read(false);
            if (silent<0 && !parts.empty()) silent = made-1;
        }
        if (stream) {
            Json event = {{"bytes",std::vector<uint8_t>(piece.begin(),piece.end())},{"id",id}};
            if (answer.active) event["parts"] = parts;
            send(event);
        }
        done = int(history.size())-n >= limit;
    };
    // Answers of a chat model begin with the same markup. Checked behind the prompt it costs a few rows, not a step of its own.
    Ids known;
    if (answer.active) known.assign(input.end()-std::min(n,GREETING_KEY),input.end());
    target.ahead.clear();
    const char * greet = std::getenv("MP_GREET");          // 0 turns it off, for comparisons
    if (const auto seen=greetings.find(known); !(greet && !std::strcmp(greet,"0")) && rounded && !hybrid && !audit && !cap && !target.greedy && answer.active && seen!=greetings.end() && (!head || plugin->follows())) {
        const auto & [last, before] = seen->second;
        const auto same = std::mismatch(last.begin(),last.end(),before.begin(),before.end()).first;
        target.ahead.assign(last.begin(),same);
        const int room = int(std::min(settings.n_batch,settings.n_ubatch))-(n-std::max(pos,ends.size()>1 ? ends[ends.size()-2] : 0));
        target.ahead.resize(std::max(0,std::min({int(target.ahead.size()),limit-1,int(settings.n_outputs_max)-1,room})));
    }
    int greeted = 0;            // how many of them were right
    int first = -1, batch_at = pos;
    double prompt_ms = 0, first_ms = 0;
    auto prefill = Clock::now(), decoding = prefill;
    // The prompt's last scores are there: choose the first token, and go on through the tokens that were checked with it.
    const auto begin = [&] {
        if (first>=0) return;
        const int row = n-1-batch_at, guesses = int(target.ahead.size());
        first = target.choose(guesses ? row : -1,size,digest);
        prompt_ms = ms(prefill); first_ms = ms(started);
        decoding = Clock::now();
        emit(first);
        for (int id=first; greeted<guesses && !done && id==target.ahead[greeted];) {
            id = target.choose(row + ++greeted,size);
            emit(id);
        }
        if (greeted<guesses) target.trim(n+greeted);
    };
    if (head) plugin->scored = begin;
    if (head) plugin->read_once(rounded && !audit);
    for (int end: ends) {
        if (end <= pos) continue;
        look();
        batch_at = pos;
        if (head) replay_ms+=plugin->prefill(input,pos,end);
        else target.submit_prompt(input,pos,end);
        if ((cap && end == checkpoint) || end == opening) llama_synchronize(target.ctx.get());   // not part of the saving
        if (cap && end == checkpoint) {
            auto saving=Clock::now();
            cache.save(target,stateful,input,end,cap,ends,-1,nullptr,rounded);
            save_ms+=ms(saving);
        }
        if (end == opening && shared_cap) {
            auto saving=Clock::now();
            openings.save(target,stateful,input,end,shared_cap,ends,-1,nullptr,rounded);
            save_ms+=ms(saving);
        }
        if (end == fork) {
            llama_synchronize(target.ctx.get());
            auto saving=Clock::now();
            now.mark(target,stateful,hybrid,end,n-end+limit,[&](size_t more) { return chat_space(more); },true);
            save_ms+=ms(saving);
        }
        pos=end;
    }
    if (head) plugin->scored = nullptr;
    // After the first token the draft read the prompt: neither prompt nor writing, so it is a number of its own.
    const double draft_read_ms = head && first>=0 ? ms(decoding) : 0;
    if (cached==n) {
        first=hit->first;
        if (audit) scores=hit->digest;
        prompt_ms=ms(prefill); first_ms=ms(started);
        decoding=Clock::now();
        emit(first);
    } else {
        begin();
        // A plugin can switch output masks in its final batch. Only resume
        // stateful predictors from a pre-tail boundary, never a final row.
        if (cap && !checkpoint && !head) {
            auto saving=Clock::now();
            cache.save(target,stateful,input,n,cap,ends,first,digest,rounded);
            save_ms+=ms(saving);
        }
    }
    if (chats) {
        const auto saving = Clock::now();
        now.mark(target,stateful,hybrid,n,limit,[&](size_t more) { return chat_space(more); });
        save_ms += ms(saving);
    }
    if (greeted && head) plugin->follow(n,n-batch_at,greeted);
    pos = n+greeted;
    target.ahead.clear();
    int proposed=0, accepted=0, rejected=0, widths[17]={};
    int cycles=0, window_tokens=0, window_guesses=0;
    double window_ms=0, best_cost=INFINITY;
    int budget = mode=="direct" ? 0 : depth;
    // Branches need the changed cache of build_t_tree. They change the order of stored rows, so only fast mode may use them.
    static const auto tree_rows = reinterpret_cast<void (*)(const int32_t *,int32_t)>(dlsym(RTLD_DEFAULT,"mp_tree_rows"));
    static const auto tree_drop = reinterpret_cast<void (*)(const int32_t *,int32_t)>(dlsym(RTLD_DEFAULT,"mp_tree_drop"));
    if (source) source->branch(tree_rows && tree_drop && rounded && !hybrid && !audit && !target.greedy);
    while (!done) {
        look();
        auto start = Clock::now();
        int width=std::min(budget,n+limit-int(history.size())-1);
        // b13044 pads a dense KV cache to 256 positions. Crossing a page
        // inside one block can select a different reduction for earlier rows.
        // Only fast mode may do that, but not when its scores are compared.
        if (!hybrid && (!rounded || audit)) width = std::min(width, 255 - pos % 256);
        Ids guesses;
        // A retrieval hit avoids draft inference. The target scores the
        // entire block and the stateful plugin still replays the kept prefix.
        bool retrieved=false;
        if (width>0 && route.minimum) {
            guesses=route.select(lookup,history,pos,width);
            retrieved=!guesses.empty();
            if (!retrieved && head)
                guesses=source->propose(history,pos,std::min(width,route.cap));
        } else if (width>0) guesses = source->propose(history,pos,width);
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
        // Row i of the check follows row before[i]. Only rows of one branch see each other.
        const bool branched = !retrieved && k>0 && !source->parents().empty();
        std::vector<int> before(k+1,-1), depths(k+1,0), path;
        for (int i=1; i<=k; ++i) {
            before[i] = branched ? source->parents()[i-1]+1 : i-1;
            depths[i] = depths[before[i]]+1;
        }
        if (branched) tree_rows(before.data(),k+1);
        target.depths = branched ? depths.data() : nullptr;
        target.submit(block.data(),pos,k+1,k+1);
        llama_synchronize(target.ctx.get());
        target_ms+=ms(t);
        target.depths = nullptr;
        if (branched) tree_rows(nullptr,0);
        t=Clock::now();
        int kept = 0;
        for (int j=0; j>=0; ) {
            int id = target.choose(j,size,digest);
            ++kept;
            path.push_back(j);
            emit(id);
            int next = -1;
            for (int i=j+1; i<=k && next<0; ++i) if (before[i]==j && block[i]==id) next = i;
            if (next<0 || done) break;
            j = next;
            ++accepted;
            if (retrieved) ++route.accepted;
        }
        select_ms+=ms(t);
        t=Clock::now();
        if (kept < k+1) {
            if (branched) {     // also the other candidates for positions that were kept
                std::vector<int> others;
                for (int i=0; i<=k; ++i) if (!std::binary_search(path.begin(),path.end(),i)) others.push_back(i);
                tree_drop(others.data(),int(others.size()));
            }
            target.trim(pos+kept);
            ++rejected;
        }
        rollback_ms+=ms(t);
        if ((!done || chats) && budget>0) {
            t=Clock::now();
            source->commit_rows(block.data(),pos,path);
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
    double decode_ms=ms(decoding)-draft_read_ms;
    if (chats) {
        now.ids.assign(history.begin(),history.begin()+pos);
        now.measure(target,hybrid);
        now.salt = salt;
        now.saved = false;
        now.drafted = head && budget>0;
    }
    if (answer.active && silent>=0) {
        if (greetings.size()>=16 && !greetings.count(known)) greetings.clear();
        auto & seen = greetings[known];
        Ids fresh(history.begin()+n,history.begin()+n+silent);
        seen.second = seen.first.empty() ? fresh : seen.first;
        seen.first = std::move(fresh);
    }
    if (answer.active) {
        const Json rest = answer.read(true);
        if (stream && !rest.empty()) send({{"bytes",Json::array()},{"parts",rest}});
    }
    Json counts=Json::object();
    for (int i=1; i<=16; ++i) if (widths[i]) counts[std::to_string(i)] = widths[i];
    rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    double decode_n=double(history.size())-n-1;
    Json result = {
        {"text",text},{"input_ids",input},{"tokens",Ids(history.begin()+n,history.end())},
        {"finish_reason",stopped ? "stop" : "length"},
        {"stats",{
            {"workload",workload},{"depth",mode=="direct" ? 0 : depth},{"predictor",mode},{"fallback",fallback},{"prompt_n",n},{"cache_n",cached},
            {"rollback_rows",int(llama_n_rs_seq(target.ctx.get()))},{"context_ms",context_ms},{"opening_n",opening},{"standard_bytes",standard.bytes()},{"shared_bytes",openings.bytes()},{"cache_bytes",cache.bytes()},{"held_n",held},{"ahead_n",read_before},{"ahead_ms",read_ms},{"fork_n",fork},{"switched",switched},{"from_file",from_file},{"files_n",files.list.size()},{"chat_bytes",now.bytes()},{"chats_n",others.list.size()},{"chats_bytes",others.bytes()},{"chats_room",chats_most ? chats_room() : 0},{"keep_ms",keep_ms},{"copy_ms",copy_ms},{"copy_steps",copy_steps},{"restore_ms",restore_ms+resume_ms},{"save_ms",save_ms},
            {"draft_n",proposed},{"accepted_n",accepted},{"rejections",rejected},
            {"widths",counts},{"prompt_ends",ends},{"prompt_ms",prompt_ms},{"first_ms",first_ms},
            {"fresh_n",n-cached},{"greeted_n",greeted},{"predicted_n",history.size()-n},
            {"prompt_tps",!cached && prompt_ms>0 ? Json(1000.0*n/prompt_ms) : Json(nullptr)},
            {"decode_tps",decode_n>0 && decode_ms>0 ? Json(1000.0*decode_n/decode_ms) : Json(nullptr)},
            {"decode_ms",decode_ms},{"target_ms",target_ms},{"select_ms",select_ms},
            {"replay_ms",replay_ms},{"draft_read_ms",draft_read_ms},{"draft_ms",draft_ms},{"rollback_ms",rollback_ms},
            {"graph_plans",plans.count-planned.count},{"graph_plan_ms",plans.ms-planned.ms},
            {"peak_rss_bytes",usage.ru_maxrss},{"wall_ms",ms(started)}
        }}
    };
    if (route.minimum) result["stats"]["proposal_route"]=route.stats();
    if (head) if (Json report=plugin->report(); !report.is_null()) result["stats"]["draft"]=report;
    if (answer.active) result["message"]={{"reasoning_content",answer.reasoning},{"content",answer.content}};
    ahead_part = std::clamp(req.value("read_ahead",0),0,int(settings.n_batch));
    if (chats && ahead_part && req.contains("messages")) {
        // Programs send answers back with their reasoning or without. This one goes on as it did before.
        told = {{"messages",req.at("messages")},{"reasoning",req.value("reasoning","raw")}};
        const bool whole = std::any_of(told["messages"].begin(),told["messages"].end(),[](const Json & m) { return !m.value("reasoning_content","").empty(); });
        Json message = {{"role","assistant"},{"content",answer.active ? answer.content : text}};
        if (whole && answer.active) message["reasoning_content"] = answer.reasoning;
        told["messages"].push_back(message);
    }
    if (audit) result["scores_sha256"]=scores.finish();
#ifdef MP_ENGINE_DIAGNOSTICS
    if (audit) result["rows"]=scores.rows;
#endif
    return result;
}

// Names the files that a saved chat depends on: name, size, and a digest of the first and the last MiB. The first one holds the description
// of the model, the last one weights. The date is not enough: two models can be written in the same second.
std::string same_model(const char * path) {
    std::string made;
    for (const char * p : {path,static_cast<const char *>(std::getenv("MP_DRAFT_MODEL"))}) {
        struct stat info;
        if (!p) continue;
        const int fd = open(p,O_RDONLY|O_CLOEXEC);
        if (fd < 0) continue;
        if (!fstat(fd,&info)) {
            Digest digest;
            std::vector<char> part(1 << 20);
            for (off_t at : {off_t(0),std::max<off_t>(0,info.st_size-off_t(part.size()))}) {
                const ssize_t n = pread(fd,part.data(),part.size(),at);
                if (n > 0) CC_SHA256_Update(&digest.state,part.data(),CC_LONG(n));
            }
            made += std::filesystem::path(p).filename().string()+" "+std::to_string(info.st_size)+" "+std::to_string(info.st_mtime)+" "+digest.finish()+"; ";
        }
        close(fd);
    }
    return made;
}

// Lines from the caller. It can tell whether one is waiting, which std::cin cannot.
struct Input {
    std::string held;
    bool ended = false;
    bool waiting(int most_ms) {
        if (ended || held.find('\n') != std::string::npos) return true;
        pollfd p{STDIN_FILENO,POLLIN,0};
        return poll(&p,1,most_ms) != 0;
    }
    bool next(std::string & line) {
        for (;;) {
            const auto end = held.find('\n');
            if (end != std::string::npos || (ended && !held.empty())) {
                line = held.substr(0,end);
                held.erase(0,end == std::string::npos ? end : end+1);
                return true;
            }
            if (ended) return false;
            char part[1<<16];
            const ssize_t n = read(STDIN_FILENO,part,sizeof(part));
            if (n > 0) held.append(part,n);
            else if (n == 0 || errno != EINTR) ended = true;
        }
    }
};
} // namespace

int main(int argc, char ** argv) try {
    check(argc==5,"expected model, context, depth and plugin name");
    llama_log_set([](ggml_log_level level,const char * text,void *) {
        if (level==GGML_LOG_LEVEL_WARN || level==GGML_LOG_LEVEL_ERROR) std::fputs(text,stderr);
        if (const char * took=std::strstr(text,"reserve took ")) { ++plans.count; plans.ms+=std::atof(took+13); }
    },nullptr);
    llama_backend_init();
    {
        auto t=Clock::now();
        Runtime runtime(argv[1],std::stoi(argv[2]),std::stoi(argv[3]),argv[4]);
        send({{"protocol",2},{"route_depths",true},{"beginning",true},{"chats_folder",true},{"architecture",runtime.arch},{"hybrid",runtime.hybrid},
              {"experts",runtime.meta(runtime.arch+".expert_count")},{"vocab",runtime.size},
              {"plugin",runtime.plugin ? argv[4] : "none"},{"mtp",runtime.mtp},{"max_depth",runtime.max_depth},{"unproven_drafting",runtime.unproven},{"gpu_memory",gpu_memory()},{"load_ms",ms(t)}});
        std::string line;
        Input input;
        for (;;) {
            // First read on in the last chat, then copy it, so that the next one does not wait for that. A program that sends its next
            // request at once is not held up by the reading.
            if (!input.waiting(AHEAD_REST)) runtime.read_ahead([&] { return input.waiting(0); });
            if (!input.waiting(0)) runtime.keep();
            // Nothing to do: read the template's beginning now, or look whether its date has changed. A waiting request goes first.
            // The short rest before it is for a question that comes right after the start: it would wait for two batches, not one.
            // Also look whether memory is short, and write chats to files if the user wants that.
            for (const auto idle = Clock::now();;) {
                const bool begins = !runtime.standing.is_null(), copies = !runtime.others.list.empty();
                int rest = copies ? runtime.write_ms : -1;
                if (begins) {
                    const int next = runtime.tried.empty() ? runtime.standing.value("rest_ms",500) : runtime.standing.value("every_ms",60000);
                    rest = copies ? std::min(rest,next) : next;
                }
                if (input.waiting(rest)) break;         // -1: until something comes
                if (begins) runtime.prepare();
                if (ms(idle) < runtime.write_ms) continue;
                for (auto & c : runtime.others.list) if (!runtime.files.write(c,[&] { return input.waiting(0); })) break;
                runtime.tight();
            }
            if (!input.next(line)) {
                // The engine ends. Two seconds for what is not in a file yet.
                const auto t = Clock::now();
                if (!runtime.files.folder.empty()) runtime.keep();
                for (auto & c : runtime.others.list) if (!runtime.files.write(c,[&] { return ms(t) > 2000; })) break;
                break;
            }
            auto req=Json::parse(line);
            if (req.contains("beginning")) {
                runtime.standing = req.at("beginning");
                runtime.standard = PrefixCache{};
                runtime.tried.clear();
                send({{"beginning",!runtime.standing.is_null()}});
                continue;
            }
            if (req.contains("chats_folder")) {
                runtime.write_ms = req.value("rest_ms",5000);
                runtime.files.use(req.at("chats_folder"),size_t(req.at("most_mb").get<int>()) << 20,same_model(argv[1])+" "+runtime.arch+" "+req.value("build",""));
                send({{"chats_folder",runtime.files.list.size()},{"usable",std::count_if(runtime.files.list.begin(),runtime.files.list.end(),[](const auto & f) { return !f.chat.ids.empty(); })}});
                continue;
            }
            if (req.contains("pressure")) {         // only tests use it
                runtime.pressed = req.at("pressure");
                runtime.look_ms = req.value("look_ms",1000);
                if (!req.contains("look_ms")) runtime.tight();         // else the next request has to notice it
                send({{"pressure",true}});
                continue;
            }
            if (req.contains("time_zone")) {        // only tests use it, to change the day
                setenv("TZ",req.at("time_zone").get<std::string>().c_str(),1);
                tzset();
                send({{"time_zone",true}});
                continue;
            }
            if (req.value("reset",false)) {
                runtime.cache = PrefixCache{};
                runtime.openings = PrefixCache{};
                runtime.target.wipe(true);          // nothing of the chats stays
                if (runtime.plugin) runtime.plugin->wipe(true);
                runtime.target.clear();
                runtime.now.forget();
                runtime.told = nullptr;
                runtime.others = SavedChats{};
                if (!req.value("keep_files",false)) runtime.files.clear();
                if (runtime.plugin) runtime.plugin->reset(false);
                send({{"reset",true}});
                continue;
            }
            send(runtime.run(req));
            // The answer is out. A request that is already waiting waits no longer than it did when clearing came first.
            // Switch it off with MP_M2_NO=TIDY.
            static const char * off = std::getenv("MP_M2_NO");
            if (off && std::strstr(off,"TIDY")) continue;
            if (!runtime.now.ids.empty()) continue;         // a kept chat is in there, and its next question goes on from it
            runtime.target.clear_ahead();
            if (runtime.plugin) runtime.plugin->clear_ahead();
        }
    }
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    send({{"error",e.what()}});
    return 1;
}
