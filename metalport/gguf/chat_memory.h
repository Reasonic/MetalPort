// The chat that is in the context's memory now, and how the next prompt can go on from it instead of starting again.
//
// The next question of a chat repeats the whole conversation. Its tokens are usually those of the last prompt, then the answer, then
// the new question. Chat templates may drop the reasoning of earlier answers, and then the new prompt leaves the old text right where
// the answer began. So each prompt's end gets a mark to go back to.
//
// What going back needs depends on the memory:
// - Plain attention: nothing. Later rows are cut off at any place, so also the common beginning of two chats is read once.
// - A sliding window: the same, as long as no row of the window before that place was overwritten. Else the mark holds a copy of them.
// - Recurrent layers: their state cannot be cut, so the mark always holds a copy.
// A draft model may be able to begin anywhere (joins) or only at marks.
// No model names here.
#pragma once

struct ChatMemory {
    struct Mark {
        int pos = 0;
        bool fork = false;                      // where another chat left the same text. It stays when newer prompts get marks
        std::vector<uint8_t> target, draft;     // of the parts that cannot be cut, empty: there was no need
    };
    static constexpr int ANYWHERE = 1, NOWHERE = INT_MAX;
    static constexpr int MARKS = 2;     // the last prompt, and the one before it for another answer to the same question
    static constexpr auto PARTS = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

    std::string salt;           // only requests with the same one may go on from this text
    int home = 0;               // the saved copy of this chat, see SavedChats
    bool saved = false;         // and whether it is up to date
    Ids ids;                    // what the memory holds, none: nothing to go on from
    int low = NOWHERE;          // from this place on, later rows can just be cut off
    bool drafted = false;       // the draft's memory holds the same text
    std::vector<Mark> marks;    // in order of their place

    size_t bytes() const {
        size_t n = ids.capacity()*sizeof(llama_token);
        for (const auto & m : marks) n += m.target.capacity()+m.draft.capacity();
        return n;
    }
    void forget() { *this = ChatMemory{}; }

    int common(const Ids & input, const std::string & by) const {
        return by != salt ? 0 : int(std::mismatch(ids.begin(),ids.end(),input.begin(),input.end()).first-ids.begin());
    }
    // How much of a prompt could be taken from this text. The last token is always read, for its scores.
    int shared(const Ids & input, const std::string & by, bool anywhere) const {
        const int same = std::min(common(input,by),int(input.size())-1);
        if (same == int(ids.size()) || (anywhere && same >= low)) return same;
        int most = 0;
        for (const auto & m : marks) if (m.pos <= same && (!m.target.empty() || m.pos >= low)) most = std::max(most,m.pos);
        return most;
    }
    // Whether a prompt that takes so much of this text is a later question of the same chat. Otherwise the two only begin alike.
    bool goes_on(int held) const { return std::any_of(marks.begin(),marks.end(),[&](const Mark & m) { return !m.fork && m.pos <= held; }); }
    // Call it when ids and the memory agree.
    void measure(const Context & target, bool hybrid) {
        const int window = llama_model_n_swa(llama_get_model(target.ctx.get())), from = llama_memory_seq_pos_min(target.memory(),0);
        low = hybrid ? NOWHERE : !window || from <= 0 ? ANYWHERE : from+window;
    }

    // Where the batches end that read only what follows the text in memory.
    static std::vector<int> pieces(int from, int n) {
        std::vector<int> ends;
        while (from < n) ends.push_back(from = std::min(n,from+4096));
        return ends;
    }

    // n tokens of a prompt were just read, perhaps with the first tokens of its answer behind them, and up to most tokens will follow.
    void mark(Context & target, ProposalSource * draft, bool hybrid, int n, int most, bool fork = false) {
        Mark m;
        m.pos = n;
        m.fork = fork;
        auto * ctx = target.ctx.get();
        const int window = llama_model_n_swa(llama_get_model(ctx));
        // A saved chat keeps only the window before its end, and a long answer overwrites older rows.
        if (hybrid || (window && n+most > window)) {
            const size_t size = llama_state_seq_get_size_ext(ctx,0,PARTS);
            m.target.resize(size);
            if (llama_state_seq_get_data_ext(ctx,m.target.data(),size,0,PARTS) != size) return;
        }
        if (draft && !draft->save_mark(m.draft)) return;
        while (!marks.empty() && marks.back().pos >= n) marks.pop_back();
        const auto plain = [](const Mark & x) { return !x.fork; };
        const auto older = std::find_if(marks.begin(),marks.end(),[&](const Mark & x) { return x.fork == fork; });
        if (fork ? older != marks.end() : std::count_if(marks.begin(),marks.end(),plain) >= MARKS) marks.erase(older);
        marks.push_back(std::move(m));
    }

    // Goes back or on to the last place from which this prompt can be read. Returns how many of its tokens the memory then holds.
    // 0: the memory may be in any state and has to be cleared.
    int resume(Context & target, ProposalSource * draft, bool hybrid, const Ids & input) {
        const int same = std::min(common(input,salt),int(input.size())-1);
        if (same<=0 || (draft && !drafted && !draft->joins())) { forget(); return 0; }
        const auto with_draft = [&](const Mark * m, int pos) {
            if (!draft) return true;
            if (!drafted) draft->reset(true);           // it did not read this text, and begins with what is new
            else if (pos == int(ids.size())) draft->resume();
            else return draft->go_back(m ? m->draft : std::vector<uint8_t>{},pos);
            return true;
        };
        const auto cut = [&](int pos) {
            return llama_memory_seq_rm(target.memory(),0,pos,-1) && llama_memory_seq_pos_max(target.memory(),0) == pos-1;
        };
        const auto stay = [&](int pos) {
            ids.resize(pos);
            while (!marks.empty() && marks.back().pos > pos) marks.pop_back();
            measure(target,hybrid);
            return pos;
        };
        if (same == int(ids.size()) && with_draft(nullptr,same)) return stay(same);
        if (same >= low && (!draft || draft->joins()) && cut(same) && with_draft(nullptr,same)) return stay(same);
        while (!marks.empty() && (marks.back().pos > same || (marks.back().target.empty() && marks.back().pos < low))) marks.pop_back();
        while (!marks.empty()) {
            const Mark & m = marks.back();
            const bool loaded = m.target.empty() || llama_state_seq_set_data_ext(target.ctx.get(),m.target.data(),m.target.size(),0,PARTS) == m.target.size();
            if (loaded && cut(m.pos) && with_draft(&m,m.pos)) return stay(m.pos);
            marks.pop_back();
        }
        forget();
        return 0;
    }
};

// Chats that are not in the context's memory now, newest first. A chat is copied after its answer was sent, so that another chat can
// use the memory. Coming back, its copy goes into the memory again. They stay in this process and are never written to a file.
struct SavedChats {
    struct Copy {
        ChatMemory chat;
        std::vector<uint8_t> target, draft;
        size_t bytes() const { return chat.bytes()+target.capacity()+draft.capacity(); }
    };
    std::list<Copy> list;
    int last = 0;               // number of the newest copy

    size_t bytes() const {
        size_t n = 0;
        for (const auto & c : list) n += c.bytes();
        return n;
    }
    void trim(size_t budget) { while (!list.empty() && bytes() > budget) list.pop_back(); }

    // Copies the chat in memory. The oldest others make room.
    void save(Context & target, ProposalSource * draft, ChatMemory & now, size_t budget) {
        if (now.ids.empty() || now.saved) return;
        list.remove_if([&](const Copy & c) { return c.chat.home == now.home && now.home; });    // the same chat, before this answer
        auto * ctx = target.ctx.get();
        llama_synchronize(ctx);
        const bool drafted = draft && now.drafted;
        if (drafted) draft->resume();
        const size_t n = llama_state_seq_get_size(ctx,0), extra = drafted ? draft->checkpoint_size() : 0, need = n+extra+now.bytes();
        now.saved = true;       // or too large: no need to try again
        if (!n || need > budget) return;
        trim(budget-need);
        Copy c;
        c.target.resize(n);
        c.draft.resize(extra);
        if (llama_state_seq_get_data(ctx,c.target.data(),n,0) != n || (extra && !draft->save_checkpoint(c.draft))) return;
        now.home = ++last;
        c.chat = now;
        c.chat.drafted = drafted && extra;
        const int window = llama_model_n_swa(llama_get_model(ctx));
        if (window && int(now.ids.size()) > window) c.chat.low = ChatMemory::NOWHERE;      // older rows are not copied
        list.push_front(std::move(c));
    }

    // The copy from which a prompt can take the most, if that is more than least.
    std::list<Copy>::iterator find(const Ids & input, const std::string & salt, bool anywhere, int least) {
        auto best = list.end();
        for (auto i = list.begin(); i != list.end(); ++i) {
            if (const int n = i->chat.shared(input,salt,anywhere); n > least) { best = i; least = n; }
        }
        return best;
    }

    // Brings a chat back. The draft has been reset. False: the memory has to be cleared.
    bool load(Context & target, ProposalSource * draft, ChatMemory & now, std::list<Copy>::iterator at) {
        target.clear();
        const Copy & c = *at;
        const int n = int(c.chat.ids.size());
        if (llama_state_seq_set_data(target.ctx.get(),c.target.data(),c.target.size(),0) != c.target.size() ||
            llama_memory_seq_pos_max(target.memory(),0) != n-1) { list.erase(at); return false; }
        now = c.chat;
        now.drafted = draft && c.chat.drafted && draft->load_checkpoint(c.draft,n);
        if (draft && !now.drafted) draft->reset(true);
        list.splice(list.begin(),list,at);
        return true;
    }
};
