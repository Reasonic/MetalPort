// DFlash2 drafts from a separate small GGUF: one pass proposes a whole block of tokens.
// It only proposes. The target scores every token and its own choice is the output.
//
// Method: "DFlash 2: Keep Drafting Parallel" (Inco AI). The draft graph is llama.cpp's. The loop, the walk
// over its candidates, the depth rule and the bookkeeping here are ours. The draft reads the inputs of a few
// target layers, so it works for any target whose graph exports them and whose GGUF names those layers.
//
// Worker settings, all read once at load:
//   MP_DRAFT_MODEL  path of the draft GGUF (required)
//   MP_DRAFT_SURE   stop before the first token below this probability, 0 to 1 (default 0: depth rule only)
//   MP_DRAFT_COSTS  "draft,feed,one row,two rows,...[,short draft]" in ms. Replaces the measurement at load, and then
//                   requests do not correct the times either. So a run can be repeated with the same depths. The report
//                   of a request lists the values in use.
//   MP_DRAFT_FIXED  1: always check the full depth. For measurements only.
//   MP_DRAFT_WORDS  0: always guess from the whole vocabulary. 1: always from its first part, if the build can.
//   MP_DRAFT_BLOCK  rows of every draft pass, 2 to the trained block. Default: the rule picks BRIEF rows or the
//                   trained block each time. Fewer rows are faster, but the draft was not trained on them.
//   MP_DRAFT_STEADY 1: check all of up to 7 tokens from a short pass, 0: let the depth rule choose. Default: 1 on
//                   the M2 family, where that was the fastest for six kinds of text, 0 elsewhere.
//   MP_DRAFT_TREE   0: check a chain of guesses also where the engine allows branches. Default: 1.
//   MP_DRAFT_REPEAT 0: never copy guesses from the prompt, see repeated_text.h. Only requests that allow branches do it. Default: 1.
//   MP_DRAFT_TRACE  1: the report lists every draft as [position, tokens, probabilities]. For measurements only.
#include "draft_depth.h"
#include "repeated_text.h"
#include <sys/sysctl.h>

// Most tokens the draft in MP_DRAFT_MODEL guesses in one pass, or limit if that is less or the file does not say.
inline int draft_block_depth(int limit) {
    const char * path = std::getenv("MP_DRAFT_MODEL");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(path ? gguf_init_from_file(path,{true,nullptr}) : nullptr,gguf_free);
    const auto key = file ? gguf_find_key(file.get(),"dflash.block_size") : -1;
    if (key<0 || gguf_get_kv_type(file.get(),key)!=GGUF_TYPE_UINT32) return limit;
    return std::clamp(int(gguf_get_val_u32(file.get(),key))-1,0,limit);
}

struct DFlash2 final : ProposalSource {
    static constexpr const char * name = "dflash2";
    static constexpr int CHUNK = 64;        // most rows given to the draft in one pass. llama.cpp reserves scores for all of them
    static constexpr int BRIEF = 8;         // rows of a short draft pass, one tile of the few-row kernels

    Context & target;
    llama_model_ptr model;                  // before the context that uses it
    Context draft;
    DraftDepth rule;
    RepeatedText repeated;
    int dim, choices, block, mask, window;  // block: rows of one draft pass
    bool causal, fixed = false, steady = false;
    std::vector<int> layers;                // the draft reads the inputs of these target layers
    const llama_vocab * vocab;
    // Verified target rows the draft has not read yet. They wait here while drafting pauses.
    std::vector<float> rows;
    // Per position of a check, in this request: how often it was reached, and how often the guess was right.
    std::vector<int> reached, right;
    int asked = 0;
    // The clock of a chain's check: from the end of propose() to commit(). Trees keep the times measured at load.
    Clock::time_point sent;
    bool learning = true, timed = false;
    // The libllama of build_t_draft_words can leave out the end of the vocabulary.
    void (*see)(int32_t) = reinterpret_cast<void (*)(int32_t)>(dlsym(RTLD_DEFAULT,"mp_draft_words"));
    DraftWords words;
    int all_words = -1, few_words = 0;      // the switch, and passes of this request with the first part only
    std::vector<int> word_turns;            // where this request went to the first part, back to all of it, and so on
    double spent[3] = {};                   // ms of this request: handing over the features, starting the pass, waiting for it
    bool tracing = false;
    bool trees = true, branching = false;
    std::vector<DraftDepth::Guess> tree;    // the guesses of the last pass, empty for a chain
    std::vector<int> above;                 // the guess before each of them
    Json trace = Json::array();
    int rows_at = 0, waiting = 0;

    static int number(const llama_model * m, const char * key, int missing) {
        char text[32];
        return llama_model_meta_val_str(m,key,text,sizeof(text))>0 ? std::atoi(text) : missing;
    }

    static bool m2_family() {
        char text[128] = {};
        size_t n = sizeof(text)-1;
        return !sysctlbyname("machdep.cpu.brand_string",text,&n,nullptr,0) && !std::strncmp(text,"Apple M2",8);
    }
    // Depth of a request that names none. A request that asks for more than this gets the depth rule.
    int usual_depth(int most) const override { return steady ? std::min(most,BRIEF-1) : most; }

    DFlash2(Context & main, llama_context_params cp) : target(main) {
        const char * path = std::getenv("MP_DRAFT_MODEL");
        check(path,"the dflash2 plugin needs a draft model");
        const auto * big = llama_get_model(target.ctx.get());
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        // A pass reads a few hundred rows of these two tables. On the CPU side they stay in the file cache.
        // MP_DRAFT_TABLES=gpu puts them on the GPU, so a pass need not stop for the lookup. For Qwen4 that is 254 MB more.
        const char * where = std::getenv("MP_DRAFT_TABLES");
        check(!where || !std::strcmp(where,"gpu") || !std::strcmp(where,"cpu"),"invalid MP_DRAFT_TABLES");
        const auto small = smaller_weights(path);
        std::vector<llama_model_tensor_buft_override> tables;
        if (!where || std::strcmp(where,"gpu")) tables.push_back({"selector_(predecessor|successor)", ggml_backend_cpu_buffer_type()});
        if (small.pattern) tables.push_back(small);
        tables.push_back({nullptr,nullptr});
        mp.tensor_buft_overrides = tables.data();
        if (small.pattern) mp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
        model.reset(llama_model_load_from_file(path,mp));
        check(bool(model),"failed to load the draft model");
        auto * m = model.get();
        check(llama_model_dflash_variant(m)==LLAMA_DFLASH_VARIANT_DFLASH2,"not a DFlash2 draft model");
        vocab = llama_model_get_vocab(m);
        dim = llama_model_n_embd(m);
        choices = llama_model_dflash_selector_top_k(m);
        block = number(m,"dflash.block_size",0);
        window = number(m,"dflash.attention.sliding_window",0);
        char text[8] = {};
        causal = llama_model_meta_val_str(m,"dflash.attention.causal",text,sizeof(text))>0 && !std::strcmp(text,"true");
        mask = llama_vocab_mask(vocab);
        check(dim==llama_model_n_embd(big) && llama_vocab_n_tokens(vocab)==llama_vocab_n_tokens(llama_model_get_vocab(big)),
              "the draft belongs to another model");
        check(block>=2 && block<=CHUNK && choices>0 && mask>=0 && mask<llama_vocab_n_tokens(vocab),"incomplete draft model");
        if (const char * s = std::getenv("MP_DRAFT_BLOCK")) {
            const int rows = std::atoi(s);
            check(rows>=2 && rows<=block,"invalid MP_DRAFT_BLOCK");
            block = rows;
        }
        for (uint32_t i=0; i<llama_model_target_layer_ids_n(m); ++i) {
            layers.push_back(llama_model_target_layer_ids(m)[i]);
            // Past this point the target drops prompt rows it does not score.
            check(layers.back()>=0 && layers.back()<llama_model_n_layer(big),"the draft needs a layer the target lacks");
        }
        check(!layers.empty(),"incomplete draft model");

        const int most = std::min(int(cp.n_outputs_max),block);    // rows of the widest check
        const bool both = !causal && !std::getenv("MP_DRAFT_BLOCK") && block>BRIEF;
        cp.n_rs_seq = 0;
        cp.ctx_other = target.ctx.get();    // the draft shares the target's embeddings and output head
        cp.n_ctx += 256;                    // a full block may reach past the last token of the target
        cp.n_batch = cp.n_ubatch = CHUNK;
        cp.swa_full = false;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = block;
        draft.init(m,cp);
        llama_set_embeddings_nextn(draft.ctx.get(),true,false);
        llama_set_causal_attn(draft.ctx.get(),causal);

        reached.assign(block,0); right.assign(block,0);
        if (const char * s = std::getenv("MP_DRAFT_SURE")) rule.sure = std::stod(s);
        if (const char * s = std::getenv("MP_DRAFT_FIXED")) fixed = std::atoi(s)!=0;
        // 0: chains only. 1: trees by the draft's own probabilities. 2: by flattened ones. Without it the chip decides.
        if (const char * s = std::getenv("MP_DRAFT_TREE")) { trees = std::atoi(s)!=0; rule.soften = std::atoi(s)>1; }
        if (const char * s = std::getenv("MP_DRAFT_WORDS")) all_words = std::atoi(s)!=0;
        if (const char * s = std::getenv("MP_DRAFT_REPEAT")) repeated.on = std::atoi(s)!=0;
        steady = m2_family();
        if (const char * s = std::getenv("MP_DRAFT_STEADY")) steady = std::atoi(s)!=0;
        if (const char * s = std::getenv("MP_DRAFT_TRACE")) tracing = std::atoi(s)!=0;
        check(rule.sure>=0 && rule.sure<=1,"invalid draft probability");
        if (const char * s = std::getenv("MP_DRAFT_COSTS")) read_costs(s,most);
        else measure(most,both);
        reset(true);        // ready for drafts: switching the features off and on again would throw the graphs away that the measurement has built
    }

    void read_costs(const char * text, int most) {
        std::vector<double> v;
        std::stringstream in(text);
        for (std::string part; std::getline(in,part,',');) v.push_back(std::stod(part));
        check(int(v.size())==most+2 || int(v.size())==most+3,"MP_DRAFT_COSTS needs two values and one per row");
        for (double x : v) check(std::isfinite(x) && x>=0,"invalid MP_DRAFT_COSTS");
        check(v[2]>0,"invalid MP_DRAFT_COSTS");
        learning = false;
        rule.draft = v[0]; rule.feed = v[1];
        rule.check.assign(v.begin()+1,v.begin()+most+2);    // check[0] is unused
        if (int(v.size())==most+3 && block>BRIEF) { rule.brief = BRIEF-1; rule.brief_draft = v.back(); }
    }

    // Time every width once per round, on an empty context, and keep the faster round. The first round also
    // compiles kernels. Kernels change with the width, so widths up to nine are all measured. The widest goes first: a context
    // keeps its last eight graphs (build_t_qwen4_graphs), so those for 1 to 8 rows are there before the first question.
    void measure(int most, bool both) {
        extract(true);
        const int size = llama_vocab_n_tokens(vocab);
        Ids ids(most);
        for (int i=0; i<most; ++i) ids[i] = (7919*(i+1))%size;
        rule.check.assign(most+1,0.);
        rule.draft = rule.feed = rule.brief_draft = INFINITY;
        std::vector<int> widths;
        for (int r=1; r<=most; ++r) if (r<=9 || r==most || r%4==0) widths.push_back(r);
        for (int round=0; round<2; ++round) {
            for (auto w=widths.rbegin(); w!=widths.rend(); ++w) {
                const int r = *w;
                target.clear();
                auto t = Clock::now();
                target.submit(ids.data(),0,r,r);
                llama_synchronize(target.ctx.get());
                for (int j=0; j<r; ++j) target.choose(j,size);
                const double cost = ms(t);
                rule.check[r] = round ? std::min(rule.check[r],cost) : cost;
            }
            draft.clear();
            rows_at = waiting = 0;
            auto t = Clock::now();
            collect(0,0,std::min(4,most));
            flush();
            llama_synchronize(draft.ctx.get());
            rule.feed = std::min(rule.feed,ms(t));
            for (int rows : {block,BRIEF}) {
                if (rows!=block && !both) continue;
                t = Clock::now();
                run_block(ids[0],std::min(4,most),rows-1);
                check(llama_get_embeddings_nextn(draft.ctx.get()),"missing draft scores");
                double & cost = rows==block ? rule.draft : rule.brief_draft;
                cost = std::min(cost,ms(t));
                draft.trim(std::min(4,most));
            }
        }
        rule.brief = both && rule.brief_draft<rule.draft ? BRIEF-1 : 0;
        for (size_t i=1; i<widths.size(); ++i)
            for (int a=widths[i-1], b=widths[i], r=a+1; r<b; ++r)
                rule.check[r] = rule.check[a]+(rule.check[b]-rule.check[a])*(r-a)/(b-a);
        target.clear();
    }

    // llama.cpp plans the memory of its graphs again after every such call, also when nothing changes: 42 to 45 ms for Qwen4
    // on an M5, at the next prompt. So only a change asks for it. MP_PLAN_AGAIN=1 asks at every request, for comparisons.
    // The flag belongs to this target context: a new one starts with every layer off.
    bool extracting = false;
    void extract(bool on) {
        static const bool always = std::getenv("MP_PLAN_AGAIN");
        if (on == extracting && !always) return;
        for (int layer : layers) llama_set_embeddings_layer_inp(target.ctx.get(),layer,on);
        extracting = on;
    }
    void clear_ahead() override { draft.clear_ahead(); }
    void wipe(bool on) override { draft.wipe(on); }
    void reset(bool enabled) override {
        extract(enabled);       // direct generation does not pay for the copies
        draft.clear();
        rows.clear();
        rows_at = waiting = 0;
        restart();
    }
    void restart() {
        timed = false;
        std::fill(spent,spent+3,0.);
        words = {}; few_words = 0; word_turns.clear();
        if (learning) rule.follow();
        rule.reset();
        repeated.reset();
        tree.clear(); above.clear();
        std::fill(reached.begin(),reached.end(),0); std::fill(right.begin(),right.end(),0);
        asked = 0;
        trace = Json::array();
    }

    bool joins() const override { return true; }
    void resume() override { flush(); restart(); }
    // The rows that are left may miss the oldest ones of the window after a long answer: weaker drafts at first, same output.
    bool go_back(const std::vector<uint8_t> &, int pos) override {
        resume();
        if (!llama_memory_seq_rm(draft.memory(),0,pos,-1) || llama_memory_seq_pos_max(draft.memory(),0) != pos-1) draft.clear();
        return true;
    }

    // Keep rows [first, first+count) of the target's last batch. The first of them has position pos.
    void collect(int pos, int first, int count) {
        if (!waiting) rows_at = pos;
        check(rows_at+waiting==pos,"draft rows out of order");
        const size_t width = size_t(dim)*layers.size();
        rows.resize((waiting+count)*width);
        for (size_t k=0; k<layers.size(); ++k) {
            const float * from = llama_get_embeddings_layer_inp(target.ctx.get(),layers[k]);
            check(from,"missing target features");
            for (int i=0; i<count; ++i)
                std::copy_n(from+size_t(first+i)*dim,dim,rows.data()+(waiting+i)*width+k*dim);
        }
        waiting += count;
    }
    void flush() {
        const size_t width = size_t(dim)*layers.size();
        auto * b = draft.batch.get();
        for (int a=0; a<waiting; a+=CHUNK) {
            llama_batch_ext_clear(b);
            for (int i=a; i<std::min(waiting,a+CHUNK); ++i) {
                llama_pos p = rows_at+i;
                const int k = llama_batch_ext_add_embd(b,0,{rows.data()+i*width,1,width});
                check(k>=0 && llama_batch_ext_set_pos(b,k,&p) && llama_batch_ext_set_output_logits(b,k,false),"draft rejected a target row");
            }
            check(llama_process(draft.ctx.get(),LLAMA_PROCESS_TYPE_DECODE,b)==0,"draft update failed");
        }
        rows_at += waiting;
        waiting = 0;
        rows.clear();
    }

    // The features sit before the last layer, so the prompt runs exactly as in direct generation.
    // The draft cannot look further back than its window, so older rows are not given to it.
    double prefill(const Ids & input,int pos,int end) override {
        target.submit_prompt(input,pos,end);
        if (scored && end==int(input.size())) scored();
        const int from = window ? std::max(pos,int(input.size())-window) : pos;
        if (from>=end) return 0;
        // After a restored prefix the draft may end before its new window. Those rows are out of reach.
        if (llama_memory_seq_pos_max(draft.memory(),0)+1<from) draft.clear();
        llama_synchronize(target.ctx.get());
        auto t = Clock::now();
        for (int a=from; a<end; a+=CHUNK) {
            collect(a,a-pos,std::min(CHUNK,end-a));
            flush();
        }
        llama_synchronize(draft.ctx.get());
        rows.shrink_to_fit();
        return ms(t);
    }

    // Kept rows behind the prompt, from the same batch of the target.
    bool follows() const override { return true; }
    void follow(int pos,int first,int count) override { collect(pos,first,count); }

    void run_block(llama_token last, int pos, int count) {
        auto * b = draft.batch.get();
        llama_batch_ext_clear(b);
        for (int i=0; i<=count; ++i) {
            llama_pos p = pos+i;
            check(llama_batch_ext_add_token(b,0,i ? mask : last)==i && llama_batch_ext_set_pos(b,i,&p) &&
                  llama_batch_ext_set_output_logits(b,i,false),"invalid draft block");
        }
        check(llama_process(draft.ctx.get(),LLAMA_PROCESS_TYPE_DECODE,b)==0,"draft failed");
    }

    Ids propose(const Ids & history,int pos,int depth) override {
        const auto start = Clock::now();
        const Ids guesses = guess(history,pos,depth);
        timed = learning && !fixed && !tracing && !branching;
        sent = Clock::now();
        if (timed && !guesses.empty() && !rule.shorter) rule.observe(0,std::chrono::duration<double,std::milli>(sent-start).count());
        return guesses;
    }
    Ids guess(const Ids & history,int pos,int depth) {
        asked = 0;
        tree.clear(); above.clear();
        // The draft gets the rows of copied tokens before its next pass, many at a time.
        if (branching) {
            const int limit = std::min(depth,int(rule.check.size())-2);
            const auto ends = [&](int id) { return llama_vocab_is_control(vocab,id) || llama_vocab_is_eog(vocab,id); };
            if (Ids copy = repeated.propose(history,limit,rule.level() ? limit : BRIEF-1,ends); !copy.empty()) return copy;
        }
        if (!fixed && !rule.wanted()) return {};
        auto t = Clock::now();
        const auto spend = [&](int part) { spent[part] += ms(t); t = Clock::now(); };
        flush();
        spend(0);
        // Inside a non-causal block every position sees all others, so a cut at depth would change the guesses.
        rule.all = steady && depth<BRIEF;
        const int count = causal ? std::min(depth,block-1) : fixed ? block-1 : rule.size(block-1,depth);
        if (see) {
            const int some = words.choose(history,llama_vocab_n_tokens(vocab),[&](int id) { return !llama_vocab_is_control(vocab,id); });
            see(all_words<0 ? some : all_words ? DraftWords::FIRST : 0);
            if (words.few!=(word_turns.size()%2==1)) word_turns.push_back(pos);
            few_words += words.few;
        }
        run_block(history.back(),pos,count);
        spend(1);
        // Row i holds the candidates for position i, then their scores after each candidate of position i-1.
        const float * lattice = llama_get_embeddings_nextn(draft.ctx.get());
        check(lattice,"missing draft scores");
        spend(2);
        Ids guesses;
        if (branching) {
            tree = rule.grow([&](int d, int from) {
                std::vector<double> p;
                if (d>=std::min(depth,count) || (d && llama_vocab_is_eog(vocab,int(lattice[size_t(d)*dim+from])))) return p;
                const float * row = lattice+size_t(d+1)*dim, * s = row+choices+from*choices;
                const double top = *std::max_element(s,s+choices);
                double sum = 0;
                for (int k=0; k<choices; ++k) { p.push_back(std::exp(double(s[k])-top)); sum += p.back(); }
                if (!std::isfinite(sum)) return std::vector<double>{};
                for (int k=0; k<choices; ++k) p[k] = row[k]>=0 && row[k]<llama_vocab_n_tokens(vocab) ? p[k]/sum : 0;
                return p;
            },depth);
            draft.trim(pos);
            for (const auto & g : tree) {
                guesses.push_back(int(lattice[size_t(g.depth+1)*dim+g.pick]));
                above.push_back(g.parent);
            }
            return guesses;
        }
        std::vector<double> chance;
        for (int i=1, from=0; i<=(tracing ? count : std::min(depth,count)); ++i) {
            const float * row = lattice+size_t(i)*dim, * s = row+choices+from*choices;
            from = int(std::max_element(s,s+choices)-s);
            double sum = 0;
            for (int k=0; k<choices; ++k) sum += std::exp(double(s[k])-s[from]);
            const int id = int(row[from]);
            if (!std::isfinite(sum) || id<0 || id>=llama_vocab_n_tokens(vocab)) break;
            guesses.push_back(id);
            chance.push_back(1/sum);
            if (llama_vocab_is_eog(vocab,id)) break;
        }
        draft.trim(pos);
        if (tracing) trace.push_back({pos,guesses,chance});
        guesses.resize(fixed ? std::min(guesses.size(),size_t(depth)) : rule.choose(chance,depth));
        asked = int(guesses.size());
        return guesses;
    }

    void commit(const llama_token *,int pos,int count) override {
        if (timed) rule.observe(asked+1,ms(sent));
        timed = false;
        const int copied = repeated.offered;        // more than 0: the draft did not run
        repeated.learn(count);
        if (copied) { if (repeated.easy) rule.copied(count,copied); }
        else if (!fixed) rule.learn(count);
        for (int i=0; i<asked && i<count; ++i) { ++reached[i]; right[i] += i+1<count; }
        asked = 0;
        collect(pos,0,count);
        if (waiting>=CHUNK) flush();
    }

    // Fixed depths, traces and the steady rule of the M2 are made for chains.
    void branch(bool on) override { branching = on && trees && !fixed && !tracing && !steady; }
    const std::vector<int> & parents() const override { return above; }
    void commit_rows(const llama_token * tokens,int pos,const std::vector<int> & kept) override {
        if (tree.empty()) return commit(tokens,pos,int(kept.size()));
        int tried = 0, held = 0;
        for (size_t j=0; j<kept.size(); ++j) {
            // Of the guesses after a row, the first in the list is the most likely one.
            const auto first = std::find(above.begin(),above.end(),kept[j]-1);
            if (first!=above.end()) {
                ++tried; ++reached[j];
                held += j+1<kept.size() && kept[j+1]-1==int(first-above.begin());
                right[j] += j+1<kept.size();
            }
            collect(pos+int(j),kept[j],1);
        }
        rule.learn(int(kept.size()),int(tree.size()),tried,held);
        repeated.learn(int(kept.size()));
        tree.clear(); above.clear();
        if (waiting>=CHUNK) flush();
    }

    // The draft holds nothing yet while the prompt is still before its window. One byte tells the two cases
    // apart. A shorter prompt with the same prefix may miss a few old rows: weaker drafts, same output.
    size_t checkpoint_size() override {
        flush();
        return 1+(llama_memory_seq_pos_max(draft.memory(),0)<0 ? 0 : llama_state_seq_get_size(draft.ctx.get(),0));
    }
    bool save_checkpoint(std::vector<uint8_t> & bytes) override {
        const size_t n = bytes.size()-1;
        bytes[0] = n>0;
        return !n || llama_state_seq_get_data(draft.ctx.get(),bytes.data()+1,n,0)==n;
    }
    bool load_checkpoint(const std::vector<uint8_t> & bytes,int pos) override {
        if (bytes.empty() || bool(bytes[0])!=(bytes.size()>1)) return false;
        draft.clear();
        const size_t n = bytes.size()-1;
        return !n || (llama_state_seq_set_data(draft.ctx.get(),bytes.data()+1,n,0)==n &&
                      llama_memory_seq_pos_max(draft.memory(),0)==pos-1);
    }

    Json report() const override {
        Json costs = {rule.draft,rule.feed};
        for (size_t r=1; r<rule.check.size(); ++r) costs.push_back(rule.check[r]);
        if (rule.brief) costs.push_back(rule.brief_draft);
        Json out = {{"costs_ms",costs},{"can_pay",rule.possible()},{"cycles",rule.cycles+repeated.copies},{"pauses",rule.rests},
                {"sure",rule.sure},{"fixed",fixed},{"tree",branching},{"steady",steady},{"planned_ms",rule.planned},{"block",block},{"few_words",few_words},{"word_turns",word_turns},{"feed_ms",spent[0]},{"start_ms",spent[1]},{"wait_ms",spent[2]},{"short_passes",rule.briefs},{"reached",reached},{"right",right}};
        if (repeated.copies) out["copied"] = {{"steps",repeated.copies},{"guesses",repeated.guesses},{"kept",repeated.kept}};
        if (tracing) out["trace"] = trace;
        return out;
    }
};
