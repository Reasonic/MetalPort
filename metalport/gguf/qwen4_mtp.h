// A single-block hidden-state predictor for the b13044 Qwen4 graph.
struct Qwen4Mtp final : ProposalSource {
    static constexpr const char * name = "qwen4-mtp";
    static bool supports(const std::string & arch) { return arch=="qwen4exp"; }

    Context & target;
    Context draft;
    const llama_vocab * vocab;
    int size;
    size_t dim;
    std::vector<float> previous;
    // Only the first proposal is conditioned on a verified target row.
    // Later positions depend on draft hidden states and must be rebuilt.
    const bool retain_first = std::getenv("MP_MTP_RETAIN_FIRST") != nullptr;
    int pending = -1;
    bool once = false;
    llama_token pending_token = -1;

    Qwen4Mtp(Context & main, llama_model * m, llama_context_params cp, bool gpu)
        : target(main), vocab(llama_model_get_vocab(m)), size(llama_vocab_n_tokens(vocab)),
          dim(llama_model_n_embd_out(m)), previous(dim) {
        cp.n_rs_seq = 0;
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = target.ctx.get();
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
        draft.init(m,cp,gpu);
        llama_set_embeddings_nextn(draft.ctx.get(),true,true);
    }

    void clear_ahead() override { draft.clear_ahead(); }
    void wipe(bool on) override { draft.wipe(on); }
    void reset(bool enabled) override {
        llama_set_embeddings_nextn(target.ctx.get(),enabled,false);
        pending = -1;
        draft.clear();
        std::fill(previous.begin(),previous.end(),0.f);
    }

    // The shifted draft input needs the preceding target row as well as
    // the draft sequence. Only complete prompt batches may be checkpointed.
    size_t checkpoint_size() override {
        size_t n=llama_state_seq_get_size(draft.ctx.get(),0);
        return n ? n+dim*sizeof(float) : 0;
    }
    bool save_checkpoint(std::vector<uint8_t> & bytes) override {
        size_t n=bytes.size()-dim*sizeof(float);
        std::memcpy(bytes.data()+n,previous.data(),dim*sizeof(float));
        return llama_state_seq_get_data(draft.ctx.get(),bytes.data(),n,0)==n;
    }
    bool load_checkpoint(const std::vector<uint8_t> & bytes,int pos) override {
        if (bytes.size()<=dim*sizeof(float)) return false;
        size_t n=bytes.size()-dim*sizeof(float);
        if (llama_state_seq_set_data(draft.ctx.get(),bytes.data(),n,0)!=n ||
            llama_memory_seq_pos_max(draft.memory(),0)!=pos-1) return false;
        std::memcpy(previous.data(),bytes.data()+n,dim*sizeof(float));
        return true;
    }

    void resume() override {
        if (pending>=0) draft.trim(pending);
        pending = -1;
        llama_set_embeddings_nextn(target.ctx.get(),true,false);
    }
    bool save_mark(std::vector<uint8_t> & bytes) override {
        bytes.resize(dim*sizeof(float));
        std::memcpy(bytes.data(),previous.data(),bytes.size());
        return true;
    }
    bool go_back(const std::vector<uint8_t> & bytes, int pos) override {
        if (bytes.size() != dim*sizeof(float)) return false;
        resume();
        if (llama_memory_seq_pos_max(draft.memory(),0) >= pos) draft.trim(pos);
        std::memcpy(previous.data(),bytes.data(),bytes.size());
        return llama_memory_seq_pos_max(draft.memory(),0) == pos-1;
    }
    void read_once(bool on) override { once = on; }
    // Fast mode: one pass over the last batch gives the first token and all hidden rows. The token is out before the draft reads.
    double read_last(const llama_token * ids, int pos, int n) {
        target.submit(ids,pos,n,1);
        if (scored) scored();
        llama_synchronize(target.ctx.get());
        auto t=Clock::now();
        replay(ids,pos,n);
        llama_synchronize(draft.ctx.get());
        llama_set_embeddings_nextn(target.ctx.get(),true,true);
        return ms(t);
    }

    // The unmasked hidden rows needed by the predictor change the final
    // FFN shape. Re-evaluate the last prompt batch with normal target
    // output selection to preserve the direct first-token score vector.
    double prefill(const Ids & input,int pos,int end) override {
        double replay_ms=0;
        const bool tail = end==int(input.size());
        if (once && tail) return read_last(input.data()+pos,pos,end-pos);
        auto * ctx = target.ctx.get();
        const auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        std::vector<uint8_t> state;
        if (tail && pos) {
            size_t bytes = llama_state_seq_get_size_ext(ctx,0,flags);
            check(bytes && bytes < (1u<<29), "unsupported tail checkpoint");
            state.resize(bytes);
            check(llama_state_seq_get_data_ext(ctx,state.data(),bytes,0,flags)==bytes,"incomplete checkpoint");
        }
        target.submit(input.data()+pos,pos,end-pos,0);
        {
            llama_synchronize(target.ctx.get());
            auto t=Clock::now();
            replay(input.data()+pos,pos,end-pos);
            llama_synchronize(draft.ctx.get());
            replay_ms+=ms(t);
        }
        if (tail) {
            if (pos) {
                check(llama_state_seq_set_data_ext(ctx,state.data(),state.size(),0,flags)==state.size(),"incomplete restore");
                target.trim(pos);
            } else target.clear();
            llama_set_embeddings_nextn(ctx,true,true);
            target.submit(input.data()+pos,pos,end-pos,1);
            const float * last = llama_get_embeddings_nextn_ith(ctx,-1);
            check(last, "missing final state");
            std::copy_n(last,dim,previous.data());
        }
        return replay_ms;
    }

    // The first hidden row of each replay comes from the preceding batch.
    // Subsequent rows must come from the target, never the speculative branch.
    void replay(const llama_token * ids, int pos, int n) {
        const float * h = llama_get_embeddings_nextn(target.ctx.get());
        check(h, "missing target state");
        draft.submit(ids,pos,n,0,previous.data(),h,dim);
        std::copy_n(h+(n-1)*dim,dim,previous.data());
    }

    Ids propose(const Ids & history, int pos, int depth) override {
        int token = history.back();
        Ids guesses;
        const float * row = previous.data();
        for (int i=0; i<depth; ++i) {
            draft.submit(&token,pos+i,1,1,row,nullptr,dim);
            token = draft.choose(0,size);
            guesses.push_back(token);
            if (llama_vocab_is_eog(vocab,token) || i+1==depth) break;
            row = llama_get_embeddings_nextn_ith(draft.ctx.get(),0);
            check(row, "missing proposal state");
        }
        if (retain_first) {
            pending = pos;
            pending_token = history.back();
            draft.trim(pos+1);
        } else {
            draft.trim(pos);
        }
        return guesses;
    }

    void commit(const llama_token * tokens,int pos,int count) override {
        if (pending == pos && count > 0 && tokens[0] == pending_token) {
            const float * h = llama_get_embeddings_nextn(target.ctx.get());
            check(h, "missing retained target state");
            if (count > 1)
                draft.submit(tokens+1,pos+1,count-1,0,h,h+dim,dim);
            std::copy_n(h+(count-1)*dim,dim,previous.data());
            if (std::getenv("MP_TRACE_VERIFY"))
                std::fprintf(stderr,"MP_RETAIN %d\n", count);
        } else {
            if (pending>=0) draft.trim(pending);
            replay(tokens,pos,count);
        }
        pending=-1;
        llama_synchronize(draft.ctx.get());
    }
};
