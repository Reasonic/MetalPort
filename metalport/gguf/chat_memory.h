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

#include <sys/mman.h>
#include <unistd.h>

// Large states, written once and then only read. So a copy shares them, and new memory is not filled with zeros first.
// The memory comes straight from the system, because what malloc gets back in such sizes still counts as used by this process. Only pages
// that were written take memory: those up to used. Behind them is some room, because the same chat will have grown a little.
struct Bytes {
    struct Block {
        uint8_t * at;
        size_t used, room;
        ~Block() { munmap(at,room); }
    };
    std::shared_ptr<Block> held;
    size_t n = 0;
    static size_t pages(size_t n) { const size_t page = getpagesize(); return (n+page-1)/page*page; }
    static void * map(void * at, size_t n) { return mmap(at,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|(at ? MAP_FIXED : 0),-1,0); }
    size_t size() const { return n; }
    size_t capacity() const { return held ? held->used : 0; }       // what it really takes
    bool empty() const { return !n; }
    uint8_t * data() const { return held ? held->at : nullptr; }
    uint8_t & operator[](size_t i) const { return held->at[i]; }
    // What was in there is lost. Memory that nobody else uses serves again, and the system gets back what is too much.
    void resize(size_t want) {
        const size_t use = pages(want);
        n = want;
        if (want && held.use_count() == 1 && use <= held->room && (use >= held->used || map(held->at+use,held->used-use) != MAP_FAILED)) {
            held->used = use;
            return;
        }
        held.reset();
        n = 0;
        if (!want) return;
        const size_t room = pages(want+want/8);
        void * at = map(nullptr,room);
        if (at == MAP_FAILED) throw std::bad_alloc();
        held.reset(new Block{static_cast<uint8_t *>(at),use,room});
        n = want;
    }
};

struct ChatMemory {
    struct Mark {
        int pos = 0;
        bool fork = false;                      // where another chat left the same text. It stays when newer prompts get marks
        Bytes target;                           // of the parts that cannot be cut, empty: there was no need
        std::vector<uint8_t> draft;
    };
    static constexpr int ANYWHERE = 1, NOWHERE = INT_MAX;
    static constexpr int MARKS = 2;     // the last prompt, and the one before it for another answer to the same question
    static constexpr auto PARTS = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

    std::string salt;           // only requests with the same one may go on from this text
    int home = 0;               // the saved copy of this chat, see SavedChats
    bool saved = false;         // and whether it is up to date
    std::string file;           // its name in the user's folder for chats, if it has one
    bool written = false;       // and whether that is up to date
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
    // space(bytes) makes room for what comes on top of this chat's own memory. False: there is not enough, and then no mark that needs a copy.
    template <class F> void mark(Context & target, ProposalSource * draft, bool hybrid, int n, int most, F space, bool fork = false) {
        // The older ones leave first, so there are never more than MARKS and one of a fork.
        while (!marks.empty() && marks.back().pos >= n) marks.pop_back();
        const auto plain = [](const Mark & x) { return !x.fork; };
        const auto older = std::find_if(marks.begin(),marks.end(),[&](const Mark & x) { return x.fork == fork; });
        if (fork ? older != marks.end() : std::count_if(marks.begin(),marks.end(),plain) >= MARKS) marks.erase(older);
        Mark m;
        m.pos = n;
        m.fork = fork;
        auto * ctx = target.ctx.get();
        const int window = llama_model_n_swa(llama_get_model(ctx));
        // A saved chat keeps only the window before its end, and a long answer overwrites older rows.
        const size_t size = hybrid || (window && n+most > window) ? llama_state_seq_get_size_ext(ctx,0,PARTS) : 0;
        const size_t text = (size_t(n)+most)*sizeof(llama_token), old = ids.capacity()*sizeof(llama_token);      // it grows by the end of the answer
        if (!space(Bytes::pages(size)+(text > old ? text-old : 0)) && size) return;
        if (size) {
            m.target.resize(size);
            if (llama_state_seq_get_data_ext(ctx,m.target.data(),size,0,PARTS) != size) return;
        }
        if (draft && !draft->save_mark(m.draft)) return;
        marks.push_back(std::move(m));
    }

    // For the copy of a hybrid model's chat: each mark holds a whole state, 80 MB for Qwen4. The next question needs only the newest one.
    // Another answer to the last question is read in full then, if other chats came between.
    void last_mark_only() {
        bool newer = false;
        for (auto i = marks.end(); i != marks.begin();) {
            --i;
            if (i->fork) continue;
            if (newer) i = marks.erase(i);
            newer = true;
        }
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
// use the memory. Coming back, its copy goes into the memory again. They stay in this process, unless the user wants files (ChatFiles).
struct SavedChats {
    struct Copy {
        ChatMemory chat;
        Bytes target;
        std::vector<uint8_t> draft;
        size_t bytes() const { return chat.bytes()+target.capacity()+draft.capacity(); }
    };
    std::list<Copy> list;
    int last = 0;               // number of the newest copy
    // Where the time of the last copy went, in ms. A new question may be waiting for it.
    std::vector<std::pair<const char *,double>> steps;

    size_t bytes() const {
        size_t n = 0;
        for (const auto & c : list) n += c.bytes();
        return n;
    }
    // The oldest leave. Returns the memory of the last one to go.
    Bytes make_room(size_t budget) {
        Bytes old;
        while (!list.empty() && bytes() > budget) { old = std::move(list.back().target); list.pop_back(); }
        return old;
    }

    // Copies the chat in memory. The oldest others make room.
    void save(Context & target, ProposalSource * draft, ChatMemory & now, size_t budget) {
        if (now.ids.empty() || now.saved) return;
        auto at = Clock::now();
        const auto lap = [&](const char * step) { steps.emplace_back(step,ms(at)); at = Clock::now(); };
        Copy c;
        for (auto i = list.begin(); i != list.end();) {         // the same chat, before this answer. Its memory serves again
            if (!now.home || i->chat.home != now.home) { ++i; continue; }
            c.target = std::move(i->target);
            i = list.erase(i);
        }
        lap("old_copy");
        auto * ctx = target.ctx.get();
        llama_synchronize(ctx);
        lap("model");           // its last step on the graphics chip
        const bool drafted = draft && now.drafted;
        if (drafted) draft->resume();
        lap("draft_rows");      // the draft still reads the last tokens
        ChatMemory chat = now;  // its marks are the same memory
        const auto * model = llama_get_model(ctx);
        if (llama_model_is_hybrid(model) || llama_model_is_recurrent(model)) chat.last_mark_only();
        const size_t n = llama_state_seq_get_size(ctx,0), extra = drafted ? draft->checkpoint_size() : 0, need = Bytes::pages(n)+extra+chat.bytes();
        now.saved = true;       // or too large: no need to try again
        if (!n || need > budget) return;
        if (Bytes old = make_room(budget-need); c.target.empty()) c.target = std::move(old);      // new memory takes longer to fill
        lap("room");
        c.target.resize(n);
        c.draft.resize(extra);
        lap("memory");
        if (llama_state_seq_get_data(ctx,c.target.data(),n,0) != n) return;
        lap("state");
        if (extra && !draft->save_checkpoint(c.draft)) return;
        lap("draft_state");
        now.home = ++last;
        now.written = false;
        chat.home = now.home; chat.written = false; chat.saved = true;
        c.chat = std::move(chat);
        c.chat.drafted = drafted && extra;
        const int window = llama_model_n_swa(model);
        if (window && int(now.ids.size()) > window) c.chat.low = ChatMemory::NOWHERE;      // older rows are not copied
        list.push_front(std::move(c));
        lap("list");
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

// Chats in a folder, only if the user asked for that, because then the text of the chats is on the disk. They outlive the process.
// One file for each chat: its tokens, then the copies. Only the same model files and the same build use it. Others are never loaded, but
// they count for the limit, and leave when they are the oldest.
struct ChatFiles {
    static constexpr char MAGIC[] = "MetalPort chat 1";
    static constexpr const char * END = ".mpchat";
    static constexpr size_t PART = size_t(16) << 20;
    struct File { std::string name; ChatMemory chat; size_t bytes = 0; };
    std::filesystem::path folder;       // empty: off
    size_t most = 0;
    std::string model;                  // what a file must have been made with
    std::list<File> list;               // newest first

    struct Handle {
        int fd = -1;
        ~Handle() { if (fd >= 0) close(fd); }
        bool get(void * to, size_t n) const {
            for (auto * p = static_cast<char *>(to); n;) {
                const ssize_t r = ::read(fd,p,std::min(n,PART));
                if (r <= 0) return false;
                p += r; n -= r;
            }
            return true;
        }
        template <class T> bool get(T & x) const { return get(&x,sizeof x); }
        template <class C> bool list(C & x, size_t limit) const {
            uint64_t n = 0;
            if (!get(n) || n > limit/sizeof(x[0])) return false;
            x.resize(n);
            return get(x.data(),n*sizeof(x[0]));
        }
    };

    // Reads what a file says about its chat. With copy also the large parts.
    bool read(const std::string & name, File & f, SavedChats::Copy * copy) const {
        Handle h{open((folder/name).c_str(),O_RDONLY)};
        struct stat info;
        char magic[sizeof MAGIC];
        std::string made;
        if (h.fd < 0 || fstat(h.fd,&info) || !h.get(magic) || std::memcmp(magic,MAGIC,sizeof MAGIC)) return false;
        const size_t limit = info.st_size;
        ChatMemory c;
        int32_t low = 0, drafted = 0, marks = 0;
        if (!h.list(made,limit) || made != model || !h.list(c.salt,limit) || !h.list(c.ids,limit) || !h.get(low) || !h.get(drafted) || !h.get(marks) || marks < 0 || marks > 8) return false;
        c.low = low; c.drafted = drafted;
        for (int i = 0; i < marks; ++i) {
            ChatMemory::Mark m;
            int32_t pos = 0, fork = 0, full = 0;
            if (!h.get(pos) || !h.get(fork) || !h.get(full)) return false;
            m.pos = pos; m.fork = fork;
            m.target.resize(full ? 1 : 0);          // the index only has to know that there is one
            c.marks.push_back(std::move(m));
        }
        c.file = name; c.written = c.saved = true;
        if (copy) {
            for (auto & m : c.marks) if (!h.list(m.target,limit) || !h.list(m.draft,limit)) return false;
            if (!h.list(copy->target,limit) || !h.list(copy->draft,limit)) return false;
            copy->chat = c;
        }
        f.name = name; f.chat = std::move(c); f.bytes = limit;
        return true;
    }
    void use(const std::string & path, size_t limit, const std::string & made) {
        list.clear();
        folder = path; most = limit; model = made;
        if (folder.empty()) return;
        // A new folder is only for this user. One that was there keeps its rights, others may use it too. The files are always 0600.
        if (folder.has_parent_path()) std::filesystem::create_directories(folder.parent_path());
        check(mkdir(folder.c_str(),0700) == 0 || std::filesystem::is_directory(folder),"cannot use the folder for chats");
        std::vector<std::pair<std::filesystem::file_time_type,std::string>> names;
        for (const auto & e : std::filesystem::directory_iterator(folder)) {
            if (e.path().extension() == END && e.is_regular_file()) names.emplace_back(e.last_write_time(),e.path().filename());
            else if (e.path().extension() == ".part" && e.path().stem().extension() == END) {        // the engine was stopped while it wrote. Other programs have .part files too
                std::error_code ignored;
                std::filesystem::remove(e.path(),ignored);
            }
        }
        std::sort(names.rbegin(),names.rend());
        for (const auto & [when, name] : names) {
            File f;
            if (!read(name,f,nullptr)) f = {name,{},size_t(std::filesystem::file_size(folder/name))};
            list.push_back(std::move(f));
        }
        trim(0);
    }
    void drop(std::list<File>::iterator at) {
        std::error_code ignored;
        std::filesystem::remove(folder/at->name,ignored);
        list.erase(at);
    }
    void trim(size_t need) {
        size_t n = need;
        for (const auto & f : list) n += f.bytes;
        while (!list.empty() && n > most) { n -= list.back().bytes; drop(std::prev(list.end())); }
    }
    // All chats of every model in the folder.
    void clear() {
        list.clear();
        if (folder.empty()) return;
        std::error_code ignored;
        for (const auto & e : std::filesystem::directory_iterator(folder,ignored)) if (e.path().extension() == END) std::filesystem::remove(e.path(),ignored);
    }
    // Writes a copy. It gives up when stop says that something more important came.
    template <class F> bool write(SavedChats::Copy & c, F stop) {
        if (folder.empty() || c.chat.written) return true;
        if (c.bytes() > most) return c.chat.written = true;
        if (c.chat.file.empty()) {
            std::random_device dice;
            char name[40];
            std::snprintf(name,sizeof name,"%08x%08x%08x%s",dice(),dice(),dice(),END);
            c.chat.file = name;
        }
        for (auto i = list.begin(); i != list.end(); ++i) if (i->name == c.chat.file) { list.erase(i); break; }     // the file stays until the new one is there
        trim(c.bytes());
        const auto part = folder/(c.chat.file+".part");
        bool good = true, stopped = false;
        {
            Handle h{open(part.c_str(),O_WRONLY|O_CREAT|O_TRUNC,0600)};
            good = h.fd >= 0 && fchmod(h.fd,0600) == 0;
            const auto put = [&](const void * from, size_t n) {
                for (auto * p = static_cast<const char *>(from); good && n;) {
                    stopped = stop();
                    const ssize_t w = stopped ? -1 : ::write(h.fd,p,std::min(n,PART));
                    good = w > 0;
                    if (good) { p += w; n -= w; }
                }
            };
            const auto number = [&](int32_t x) { put(&x,sizeof x); };
            const auto all = [&](const auto & x) { const uint64_t n = x.size(); put(&n,sizeof n); put(x.data(),n*sizeof(x[0])); };
            put(MAGIC,sizeof MAGIC);
            all(model); all(c.chat.salt); all(c.chat.ids);
            number(c.chat.low); number(c.chat.drafted); number(int(c.chat.marks.size()));
            for (const auto & m : c.chat.marks) { number(m.pos); number(m.fork); number(!m.target.empty()); }
            for (const auto & m : c.chat.marks) { all(m.target); all(m.draft); }
            all(c.target); all(c.draft);
        }
        std::error_code failed;
        if (good) std::filesystem::rename(part,folder/c.chat.file,failed);
        if (!good || failed) {
            std::filesystem::remove(part,failed);
            return c.chat.written = !stopped;       // a full disk: no need to try again
        }
        c.chat.written = true;
        File f;
        if (read(c.chat.file,f,nullptr)) list.push_front(std::move(f));
        return true;
    }
    std::list<File>::iterator find(const Ids & input, const std::string & salt, bool anywhere, int least) {
        auto best = list.end();
        for (auto i = list.begin(); i != list.end(); ++i) if (const int n = i->chat.shared(input,salt,anywhere); n > least) { best = i; least = n; }
        return best;
    }
};
