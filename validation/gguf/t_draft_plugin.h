// DFlash2 drafts for Qwen4: a block of up to seven tokens from one pass of a small
// separate model. It only proposes. The target still scores every token.
// Method: DFlash 2 (Inco AI). Graph: llama.cpp b13044, with corrected target features.
struct DFlash2 final : ProposalSource {
    static constexpr const char * name = "dflash2";
    static constexpr int choices = 16, window = 2048;
    static bool supports(const std::string & arch) { return arch=="qwen4exp"; }

    Context & target;
    llama_model_ptr model;
    Context draft;
    int mask, dim, rows = 0;
    // Stop the block once the chance that all of it survives falls below this.
    const float floor = std::getenv("T_DRAFT_FLOOR") ? std::stof(std::getenv("T_DRAFT_FLOOR")) : 0.f;

    // Verify 3 or 7 tokens. T_DRAFT_PAIR=extra,rate,change: ms that 7 costs over 3, ms a kept token
    // is worth, ms lost when the verified width changes. Unset: the floor decides alone.
    double extra = 0, rate = 0, change = 0;
    int before = -1;

    DFlash2(Context & main, llama_context_params cp) : target(main) {
        if (const char * text = std::getenv("T_DRAFT_PAIR"))
            check(std::sscanf(text,"%lf,%lf,%lf",&extra,&rate,&change)==3 && rate>0, "bad T_DRAFT_PAIR");
        const char * path = std::getenv("T_DRAFT_GGUF");
        check(path, "set T_DRAFT_GGUF");
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        model.reset(llama_model_load_from_file(path,mp));
        check(bool(model), "failed to load the draft");
        auto * m = model.get(), * big = const_cast<llama_model *>(llama_get_model(target.ctx.get()));
        check(llama_model_dflash_variant(m)==LLAMA_DFLASH_VARIANT_DFLASH2 && llama_model_dflash_selector_top_k(m)==choices &&
              llama_model_n_embd(m)==llama_model_n_embd(big) &&
              llama_vocab_n_tokens(llama_model_get_vocab(m))==llama_vocab_n_tokens(llama_model_get_vocab(big)), "draft and target differ");
        dim = llama_model_n_embd(m);
        mask = llama_vocab_mask(llama_model_get_vocab(m));
        auto * ctx = target.ctx.get();
        for (uint32_t i=0; i<llama_model_target_layer_ids_n(m); ++i)
            llama_set_embeddings_layer_inp(ctx,llama_model_target_layer_ids(m)[i],true);
        llama_set_embeddings_layer_inp_dev(ctx,true);
        cp.n_rs_seq = 0;
        cp.ctx_other = ctx;
        cp.n_batch = cp.n_ubatch = window;
        cp.swa_full = false;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 8;
        draft.init(m,cp);
        check(llama_supports_embd_row(draft.ctx.get()), "no shared feature buffer");
        llama_set_embeddings_nextn(draft.ctx.get(),true,false);
        llama_set_causal_attn(draft.ctx.get(),true);
    }

    void reset(bool) override {
        before = -1;
        llama_set_embeddings_nextn(target.ctx.get(),false,false);
        draft.clear();
    }

    // Rows [first, first+count) of the target's last batch, whose first token sits at pos.
    void feed(int pos, int first, int count) {
        auto * b = draft.batch.get();
        for (int a=first; a<first+count; a+=window) {
            llama_batch_ext_clear(b);
            for (int i=a; i<std::min(first+count,a+window); ++i) {
                llama_pos p = pos+i;
                const int k = llama_batch_ext_add_embd_row(b,0,i);
                check(k>=0 && llama_batch_ext_set_pos(b,k,&p) && llama_batch_ext_set_output_logits(b,k,false), "feature row rejected");
            }
            check(llama_process(draft.ctx.get(),LLAMA_PROCESS_TYPE_DECODE,b)==0, "draft update failed");
        }
    }

    // The five features come before the last layer, so the prompt runs exactly
    // like direct generation. Only the draft's attention window is fed.
    double prefill(const Ids & input,int pos,int end) override {
        const int n = int(input.size()), from = std::max(pos,n-window);
        target.submit(input.data()+pos,pos,end-pos,end==n);
        if (from>=end) return 0;
        llama_synchronize(target.ctx.get());
        auto t=Clock::now();
        feed(pos,from-pos,end-from);
        llama_synchronize(draft.ctx.get());
        return ms(t);
    }

    Ids propose(const Ids & history,int pos,int depth) override {
        auto * b = draft.batch.get();
        llama_batch_ext_clear(b);
        // Attention inside the block is causal, so a shorter block gives the same first tokens.
        for (int i=0; i<=depth; ++i) {
            llama_pos p = pos+i;
            check(llama_batch_ext_add_token(b,0,i ? mask : history.back())==i && llama_batch_ext_set_pos(b,i,&p) &&
                  llama_batch_ext_set_output_logits(b,i,false), "invalid draft block");
        }
        check(llama_process(draft.ctx.get(),LLAMA_PROCESS_TYPE_DECODE,b)==0, "draft failed");
        const float * lattice = llama_get_embeddings_nextn(draft.ctx.get());
        check(lattice, "missing draft scores");
        Ids guesses;
        int from = 0;
        double alive = 1, gain = 0;
        for (int i=1; i<=depth; ++i) {
            const float * row = lattice+size_t(i)*dim, * s = row+choices+from*choices;
            from = int(std::max_element(s,s+choices)-s);
            double sum = 0;
            for (int k=0; k<choices; ++k) sum += std::exp(double(s[k]-s[from]));
            alive /= sum;
            if (alive<floor) break;
            if (i>3) gain += alive;
            guesses.push_back(int(row[from]));
        }
        if (rate>0 && depth>3) {
            const double worth = gain*rate - extra - (before!=7 ? change : 0) + (before!=3 ? change : 0);
            if (worth<=0) guesses.resize(3);
        }
        before = int(guesses.size());
        draft.trim(pos);
        return guesses;
    }

    void commit(const llama_token *,int pos,int count) override { feed(pos,0,count); }
};

// Both drafts in one request. They take turns first, then the one that spends less time
// per kept token goes on, and the other gets a short turn now and then.
// Only step times and kept counts decide, so the choice cannot select an output token.
struct Duel final : ProposalSource {
    static constexpr const char * name = "duel";
    Context & target;
    Qwen4Mtp mtp;
    DFlash2 block;
    int first = 32, again = 4, gap = 64, native = 3;
    double keep = .98, prior = 1.05;
    // MTP rows wait here while DFlash2 drafts, and enter MTP in one pass when its turn comes.
    Ids waiting;
    std::vector<float> hidden;
    int waiting_pos = 0;
    int who = 0, left = 0, since = 0, phase = 0, kept = 0, used[2] = {};
    double spent[2] = {}, got[2] = {};
    bool open = false;
    Clock::time_point start;

    Duel(Context & main, llama_model * m, llama_context_params cp, bool gpu) : target(main), mtp(main,m,cp,gpu), block(main,cp) {
        if (const char * text = std::getenv("T_DUEL"))
            check(std::sscanf(text,"%d,%d,%d,%lf,%lf,%d",&first,&again,&gap,&keep,&prior,&native)==6, "bad T_DUEL");
        check(first>0 && again>=0 && gap>0 && native>=1 && native<=7, "bad T_DUEL");
    }
    void reset(bool enabled) override {
        if (used[0]+used[1]) std::fprintf(stderr,"T_DUEL kept DFlash2 %d MTP %d\n",used[0],used[1]);
        mtp.reset(enabled);
        block.draft.clear();
        block.before = -1;
        waiting.clear(); hidden.clear();
        who = since = phase = kept = used[0] = used[1] = 0;
        left = first;
        open = false;
        for (int w : {0,1}) spent[w] = got[w] = 0;
    }
    double prefill(const Ids & input,int pos,int end) override {
        double t = mtp.prefill(input,pos,end);
        const int from = std::max(pos,int(input.size())-DFlash2::window);
        if (from>=end) return t;
        llama_synchronize(target.ctx.get());
        auto s = Clock::now();
        block.feed(pos,from-pos,end-from);
        llama_synchronize(block.draft.ctx.get());
        return t+ms(s);
    }
    void settle() {
        for (int w : {0,1}) if (w==who) { spent[w] *= keep; got[w] *= keep; }
        spent[who] += ms(start);
        got[who] += kept;
        used[who] += kept;
        if (--left>0) return;
        if (phase<2 && ++phase==1) { who = 1; left = first; return; }
        const int best = spent[0]/got[0] < prior*spent[1]/got[1] ? 0 : 1;
        ++since;
        if (again && since%std::max(1,gap/again)==0) { who = 1-best; left = again; }
        else { who = best; left = again ? again : 8; }
    }
    Ids propose(const Ids & history,int pos,int depth) override {
        if (open) settle();
        start = Clock::now();
        open = true;
        kept = 0;
        if (!who) return block.propose(history,pos,depth);
        if (!waiting.empty()) {
            const size_t dim = mtp.dim;
            const int n = int(waiting.size()), step = 256;
            for (int a=0; a<n; a+=step) {
                const int c = std::min(step,n-a);
                mtp.draft.submit(waiting.data()+a,waiting_pos+a,c,0,mtp.previous.data(),hidden.data()+a*dim,dim);
                std::copy_n(hidden.data()+size_t(a+c-1)*dim,dim,mtp.previous.data());
            }
            waiting.clear(); hidden.clear();
        }
        Ids guesses = mtp.propose(history,pos,std::min(depth,native));
        block.before = int(guesses.size());
        return guesses;
    }
    void commit(const llama_token * tokens,int pos,int count) override {
        kept = count;
        block.feed(pos,0,count);
        if (who) { mtp.commit(tokens,pos,count); return; }
        const float * h = llama_get_embeddings_nextn(target.ctx.get());
        check(h, "missing target state");
        if (waiting.empty()) waiting_pos = pos;
        waiting.insert(waiting.end(),tokens,tokens+count);
        hidden.insert(hidden.end(),h,h+size_t(count)*mtp.dim);
    }
};
