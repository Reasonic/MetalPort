"""Worker for build_t_cycle_chain.py: see t_cycle_plugin.h. Any other Metal library gets the old cycle.

chainpick: chained drafts, replay ahead, prompt rows on the GPU, vector pick. T_CYCLE selects parts (d, r, p), T_CYCLE= (empty) is
the old cycle with the vector pick, for a fair comparison inside one build.
chainlong: chainpick, but the GPU buffer for prompt rows (134 MB) is only made for long prompts.
chainjoin: chainpick with expert's larger prompt chunks (build_t_expert_worker, join4).
"""
from pathlib import Path

from metalport.gguf import engine
from . import build_draft_gate as gate
from . import build_t_decode_worker as decode
from .build_moe import replace_once

MODES = ("chainpick", "chainjoin", "chainlong")
PLUGIN = Path(__file__).with_name("t_cycle_plugin.h")

PROPOSE = """    Ids propose(const Ids & history, int pos, int depth) override {
        if (chain.drafts && depth > 1) return propose_chain(history,pos,depth);
"""
CHAINED = """    // All steps are queued at once. Steps after the first read their token and state on the GPU.
    Ids propose_chain(const Ids & history, int pos, int depth) {
        const auto & api = *chain.api;
        const llama_token first = history.back();
        {
            ChainScope hold(api.hold);
            for (int i=0; i<depth; ++i) {
                if (i) api.feed(0,i-1);
                draft.submit(&first,pos+i,1,1,previous.data(),nullptr,dim);
                api.choose(i);
                chain.mark();
            }
            api.flush();
        }
        draft.trim(pos);
        const int32_t * picked = api.tokens();
        check(picked,"draft execution failed");
        chain.mark();
        // End where the old cycle ends, so the target gets the same blocks. Steps past the end are wasted.
        Ids guesses;
        for (int i=0; i<depth; ++i) {
            check(picked[i]>=0 && picked[i]<size,"invalid draft token");
            guesses.push_back(picked[i]);
            if (llama_vocab_is_eog(vocab,picked[i])) break;
        }
        return guesses;
    }

    // Called while the target checks the block. Reads its hidden rows on the GPU.
    bool ahead(const llama_token * tokens, int pos, int count) override {
        if (!chain.replay) return false;
        const auto & api = *chain.api;
        llama_synchronize(draft.ctx.get());   // drafts are done: releases them and reports errors
        filler.resize(size_t(count)*dim);
        ChainScope hold(api.hold);
        checked = api.states();   // the draft graph below may record its own
        check(checked, "missing target state");
        for (int i=1; i<count; ++i) api.follow(i,i-1);
        draft.submit(tokens,pos,count,0,previous.data(),filler.data(),dim);
        replayed = pos;
        return true;
    }

"""


def sources(mode):
    if mode not in MODES:
        raise ValueError(mode)
    cpp, header = decode.sources("fastpick")
    header = replace_once(header, "    Ids propose(const Ids & history, int pos, int depth) override {\n", CHAINED + PROPOSE)
    header = replace_once(header, "    int pending = -1;\n", "    int pending = -1;\n    bool rows = false;\n    int replayed = -1;\n    const float * checked = nullptr;\n    std::vector<float> filler;\n")
    header = replace_once(header, "        draft.init(m,cp,gpu);\n", "        draft.init(m,cp,gpu);\n        if (!gpu && !retain_first) chain.init(m,dim);\n")
    header = replace_once(header, "    void commit(const llama_token * tokens,int pos,int count) override {\n", """\
    void commit(const llama_token * tokens,int pos,int count) override {
        if (replayed == pos && count > 0) {
            draft.trim(pos+count);
            std::copy_n(checked+(count-1)*dim,dim,previous.data());
            replayed = -1;
            return;
        }
""")
    # The first draft step may be queued behind the replay, so nothing may write its inputs directly.
    header = replace_once(header, "    void reset(bool enabled) override {\n", """\
    ~Qwen4Mtp() override { if (chain.api) { chain.api->hold(false); chain.api->drain(); } }

    void reset(bool enabled) override {
        replayed = -1;
        if (chain.api) chain.api->drain();
""")
    header = replace_once(header, "        llama_set_embeddings_nextn(target.ctx.get(),enabled,false);\n", """\
        llama_set_embeddings_nextn(target.ctx.get(),enabled,false);
        rows = enabled && chain.prompt && llama_set_embeddings_nextn_dev(target.ctx.get(),true);
        if (rows && !llama_set_ctx_state_src(draft.ctx.get(),target.ctx.get())) {
            llama_set_embeddings_nextn_dev(target.ctx.get(),false);
            rows = false;
        }
""")
    header = replace_once(header, "        target.submit(input.data()+pos,pos,end-pos,0);\n        {\n", """\
        target.submit(input.data()+pos,pos,end-pos,0);
        if (rows) {
            llama_synchronize(ctx);   // the draft would wait for the rows anyway, this keeps replay_ms honest
            auto t=Clock::now();
            replay_rows(input.data()+pos,pos,end-pos);
            if (tail) llama_synchronize(draft.ctx.get());
            replay_ms+=ms(t);
        } else {
""")
    header = replace_once(header, "    // The first hidden row of each replay comes from", """\
    // The same with the target's rows still on the GPU. The spare row behind them holds the previous one.
    void replay_rows(const llama_token * ids, int pos, int n) {
        auto * ctx = target.ctx.get();
        const int spare = llama_n_batch(ctx);
        check(llama_set_embeddings_nextn_rows(ctx,spare,1,previous.data()),"missing row buffer");
        draft.submit_rows(ids,pos,n,spare);
        check(llama_get_embeddings_nextn_rows(ctx,n-1,1,previous.data()),"missing target state");
    }

    // The first hidden row of each replay comes from""")
    for old in ("            draft.submit(&token,pos+i,1,1,row,nullptr,dim);\n",):
        header = replace_once(header, old, "            if (i==0) llama_synchronize(draft.ctx.get());\n" + old)

    top, _, inside = PLUGIN.read_text().partition("// ---- below: inside the worker's namespace ----\n")
    cpp = replace_once(cpp, "namespace {\nusing Json = nlohmann::json;\n", top + "\nnamespace {\nusing Json = nlohmann::json;\n")
    cpp = replace_once(cpp, "struct ProposalSource {\n", inside + "\nstruct ProposalSource {\n    Chain chain;\n")
    cpp = replace_once(cpp, "    virtual void commit(const llama_token * tokens,int pos,int count) = 0;\n",
                       "    virtual void commit(const llama_token * tokens,int pos,int count) = 0;\n"
                       "    // Optional: replay the whole block while the target still checks it. commit then only trims.\n"
                       "    virtual bool ahead(const llama_token *,int,int) { return false; }\n")
    cpp = replace_once(cpp, "    int choose(int row, int vocab, Digest * digest = nullptr) {\n", """\
    // Hidden states are rows of the target's GPU buffer: row i-1 for token i, `initial` for the first.
    void submit_rows(const llama_token * ids, int pos, int count, int initial) {
        auto * b = batch.get();
        llama_batch_ext_clear(b);
        for (int i = 0; i < count; ++i) {
            llama_pos p = pos + i;
            check(llama_batch_ext_add_token(b, 0, ids[i]) == i && llama_batch_ext_set_pos(b, i, &p) &&
                  llama_batch_ext_set_output_logits(b, i, false) &&
                  llama_batch_ext_set_embd_state_row(b, i, i ? i-1 : initial), "invalid batch");
        }
        check(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b) == 0, "graph execution failed");
    }

    int choose(int row, int vocab, Digest * digest = nullptr) {
""")
    cpp = replace_once(cpp, """        target.submit(block.data(),pos,k+1,k+1);
        llama_synchronize(target.ctx.get());
        target_ms+=ms(t);
""", """        Chain & chain = source->chain;
        const float * rows = nullptr;
        if (chain.api && chain.replay && k>0) {
            {
                ChainScope grab(chain.api->grab);
                target.submit(block.data(),pos,k+1,k+1);
            }
            rows = chain.api->scores();
            check(rows,"missing scores");
            chain.mark();
            source->ahead(block.data(),pos,k+1);
            chain.mark();
            llama_synchronize(target.ctx.get());
            chain.mark();
        } else {
            if (chain.api) chain.api->drain();   // an earlier replay may still read the target's rows
            target.submit(block.data(),pos,k+1,k+1);
            llama_synchronize(target.ctx.get());
        }
        target_ms+=ms(t);
""")
    cpp = replace_once(cpp, "            int id = target.choose(j,size,digest);\n            ++kept;\n", """\
            int id;
            if (rows) {
                const float * row = rows + size_t(j)*size;
                if (digest) digest->add(row,size);
                id = mp_pick(row,size);
            } else id = target.choose(j,size,digest);
            ++kept;
""")
    cpp = replace_once(cpp, "        pos+=kept;\n        ++cycles;\n", "        pos+=kept;\n        ++cycles;\n        chain.mark();\n        chain.line();\n")
    if mode == "chainlong":
        start = header.index("        rows = enabled && chain.prompt && llama_set")
        stop = header.index("        pending = -1;\n", start)
        header = header[:start] + "        rows = false;\n" + header[stop:]
        header = replace_once(header, "        const bool tail = end==int(input.size());\n", """\
        const bool tail = end==int(input.size());
        if (chain.prompt && !rows && end-pos >= 1024) {
            rows = llama_set_embeddings_nextn_dev(target.ctx.get(),true);
            if (rows && !llama_set_ctx_state_src(draft.ctx.get(),target.ctx.get())) {
                llama_set_embeddings_nextn_dev(target.ctx.get(),false);
                rows = false;
            }
        }
""")
    if mode == "chainjoin":
        from . import build_t_expert_worker as expert   # only this mode needs it
        return expert.patch(cpp, header, "join4")
    return cpp, header


def build(source, control, dest, mode):
    text, keep = sources(mode), gate.sources
    gate.sources = lambda _: text
    try:
        gate.build(source, control, dest, mode)
    finally:
        gate.sources = keep
