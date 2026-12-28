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
//   MP_DRAFT_COSTS  "draft,feed,one row,two rows,..." in ms. Replaces the measurement at load, so a run
//                   can be repeated with the same depths. The report of a request lists the values in use.
//   MP_DRAFT_FIXED  1: always check the full depth. For measurements only.
#include "draft_depth.h"

struct DFlash2 final : ProposalSource {
    static constexpr const char * name = "dflash2";
    static constexpr int CHUNK = 512;       // most rows given to the draft in one pass

    Context & target;
    llama_model_ptr model;                  // before the context that uses it
    Context draft;
    DraftDepth rule;
    int dim, choices, block, mask, window;
    bool causal, fixed = false;
    std::vector<int> layers;                // the draft reads the inputs of these target layers
    const llama_vocab * vocab;
    // Verified target rows the draft has not read yet. They wait here while drafting pauses.
    std::vector<float> rows;
    int rows_at = 0, waiting = 0;

    static int number(const llama_model * m, const char * key, int missing) {
        char text[32];
        return llama_model_meta_val_str(m,key,text,sizeof(text))>0 ? std::atoi(text) : missing;
    }

    DFlash2(Context & main, llama_context_params cp) : target(main) {
        const char * path = std::getenv("MP_DRAFT_MODEL");
        check(path,"the dflash2 plugin needs a draft model");
        const auto * big = llama_get_model(target.ctx.get());
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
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
        for (uint32_t i=0; i<llama_model_target_layer_ids_n(m); ++i) {
            layers.push_back(llama_model_target_layer_ids(m)[i]);
            // Past this point the target drops prompt rows it does not score.
            check(layers.back()>=0 && layers.back()<llama_model_n_layer(big),"the draft needs a layer the target lacks");
        }
        check(!layers.empty(),"incomplete draft model");

        const int most = std::min(int(cp.n_outputs_max),block);    // rows of the widest check
        cp.n_rs_seq = 0;
        cp.ctx_other = target.ctx.get();    // the draft shares the target's embeddings and output head
        cp.n_ctx += 256;                    // a full block may reach past the last token of the target
        cp.n_batch = cp.n_ubatch = CHUNK;
        cp.swa_full = false;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = block;
        draft.init(m,cp);
        llama_set_embeddings_nextn(draft.ctx.get(),true,false);
        llama_set_causal_attn(draft.ctx.get(),causal);

        if (const char * s = std::getenv("MP_DRAFT_SURE")) rule.sure = std::stod(s);
        if (const char * s = std::getenv("MP_DRAFT_FIXED")) fixed = std::atoi(s)!=0;
        check(rule.sure>=0 && rule.sure<=1,"invalid draft probability");
        if (const char * s = std::getenv("MP_DRAFT_COSTS")) read_costs(s,most);
        else measure(most);
        reset(false);
    }

    void read_costs(const char * text, int most) {
        std::vector<double> v;
        std::stringstream in(text);
        for (std::string part; std::getline(in,part,',');) v.push_back(std::stod(part));
        check(int(v.size())==most+2,"MP_DRAFT_COSTS needs two values and one per row");
        for (double x : v) check(std::isfinite(x) && x>=0,"invalid MP_DRAFT_COSTS");
        check(v[2]>0,"invalid MP_DRAFT_COSTS");
        rule.draft = v[0]; rule.feed = v[1];
        rule.check.assign(v.begin()+1,v.end());     // check[0] is unused
    }

    // Time every width once per round, on an empty context, and keep the faster round. The first round also
    // compiles kernels. Kernels change with the width, so widths up to nine are all measured.
    void measure(int most) {
        extract(true);
        const int size = llama_vocab_n_tokens(vocab);
        Ids ids(most);
        for (int i=0; i<most; ++i) ids[i] = (7919*(i+1))%size;
        rule.check.assign(most+1,0.);
        rule.draft = rule.feed = INFINITY;
        std::vector<int> widths;
        for (int r=1; r<=most; ++r) if (r<=9 || r==most || r%4==0) widths.push_back(r);
        for (int round=0; round<2; ++round) {
            for (int r : widths) {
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
            t = Clock::now();
            run_block(ids[0],std::min(4,most),block-1);
            check(llama_get_embeddings_nextn(draft.ctx.get()),"missing draft scores");
            rule.draft = std::min(rule.draft,ms(t));
        }
        for (size_t i=1; i<widths.size(); ++i)
            for (int a=widths[i-1], b=widths[i], r=a+1; r<b; ++r)
                rule.check[r] = rule.check[a]+(rule.check[b]-rule.check[a])*(r-a)/(b-a);
        target.clear();
    }

    void extract(bool on) {
        for (int layer : layers) llama_set_embeddings_layer_inp(target.ctx.get(),layer,on);
    }
    void reset(bool enabled) override {
        extract(enabled);       // direct generation does not pay for the copies
        draft.clear();
        rows.clear();
        rows_at = waiting = 0;
        rule.reset();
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
        target.submit(input.data()+pos,pos,end-pos,end==int(input.size()));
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
        if (!fixed && !rule.wanted()) return {};
        flush();
        // Inside a non-causal block every position sees all others, so its length must stay as trained.
        const int count = causal ? std::min(depth,block-1) : block-1;
        run_block(history.back(),pos,count);
        // Row i holds the candidates for position i, then their scores after each candidate of position i-1.
        const float * lattice = llama_get_embeddings_nextn(draft.ctx.get());
        check(lattice,"missing draft scores");
        Ids guesses;
        std::vector<double> chance;
        for (int i=1, from=0; i<=std::min(depth,count); ++i) {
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
        guesses.resize(fixed ? guesses.size() : rule.choose(chance,depth));
        return guesses;
    }

    void commit(const llama_token *,int pos,int count) override {
        if (!fixed) rule.learn(count);
        collect(pos,0,count);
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
        return {{"costs_ms",costs},{"can_pay",rule.possible()},{"cycles",rule.cycles},{"pauses",rule.rests},
                {"sure",rule.sure},{"fixed",fixed},{"planned_ms",rule.planned},{"block",block}};
    }
};
