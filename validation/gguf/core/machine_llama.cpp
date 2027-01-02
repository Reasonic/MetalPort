// A stand-in for our own engine behind engine_c.h: llama.cpp on the processor, for tests of everything around the engine with tiny models. Not
// part of a release.
//
// A row in a block is its token and a stamp of all text before it, where the engine has keys and values. What a chat's text is, the stand-in
// reads from the blocks it is given, and only from there. So a wrong table, a missing copy, a block that was given back too early or is written
// by two chats ends the program with a reason. The numbers come from a few sequences of one llama.cpp context. A sequence that lacks tokens of
// that text reads them again by itself.
// Guesses are copied from the chat's own text, and many are wrong. A round is calculated when it is handed over, from what the round before
// left, which the worker has not accepted yet: as on the chip.
#include "engine_c.h"
#include "llama-cpp.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <thread>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Ids = std::vector<int32_t>;
using Clock = std::chrono::steady_clock;
constexpr int GUESSES = 7, KINDS = 2;
constexpr uint64_t BYTES[KINDS] = {4096,6144};         // of a token. Made up, so that tests can make memory short
int number(const char * name, int usual) { const char * v = std::getenv(name); return v ? std::atoi(v) : usual; }
void need(bool ok, const char * what) { if (!ok) throw std::runtime_error(what); }
double ms(Clock::time_point from) { return std::chrono::duration<double,std::milli>(Clock::now()-from).count(); }

struct Row { int32_t token; uint32_t stamp; };
uint32_t next_stamp(uint32_t before, int32_t token) { return (before^uint32_t(token+1))*16777619u+0x9e37u; }

// Noise for one token at one place in the text, for answers with a temperature.
double noise(uint64_t seed, int place, int token) {
    uint64_t x = seed*0x9e3779b97f4a7c15u+uint64_t(place)*0xbf58476d1ce4e5b9u+uint64_t(token)*0x94d049bb133111ebu;
    for (int i = 0; i < 3; ++i) x = (x^(x >> 29))*0xbf58476d1ce4e5b9u;
    return -std::log(-std::log((double(x >> 12)+0.5)/double(uint64_t(1) << 52)));
}

template <class T> auto tell(T & i, int most, int) -> decltype((void)i.most) { i.most = most; }       // if the border has that field already
template <class T> void tell(T &, int, long) {}
struct Seq { Ids text; uint64_t chat = 0, used = 0; };
struct Going { Ids text; int32_t token = 0; int rounds = 0, left = 0, over = 0; mp_choice choice{}; };          // a chat with rounds under way: what the chip knows and the caller does not
// What lies in a state of fixed size (MP_TEST_STATE: its bytes) or in a copy of one: who wrote it last, from which tokens it can go on, and the stamps of the text up to
// each of them.
constexpr uint32_t WRITTEN = 0x57a7e5;
struct State { uint32_t is; uint64_t chat; int32_t from, rows; uint32_t stamp[1]; };
struct Flight { mp_result result{}; std::vector<uint64_t> chats; std::set<uint64_t> places; };

}  // namespace

struct mp_engine {
    llama_model_ptr model;
    llama_context_ptr ctx;
    llama_batch_ext * batch = nullptr;
    mp_info about{};
    std::string error;
    std::vector<Seq> seqs;
    uint64_t clock = 0;
    std::map<uint64_t, uint64_t> blocks;        // place -> bytes, all that were given out
    std::map<uint64_t, Going> going;
    std::deque<Flight> flights;
    struct { bool is = false; mp_part part{}; std::vector<uint64_t> tables[KINDS]; Ids ids; bool last = false; int guesses = 0; } piece;
    int32_t (*stop)(void *) = nullptr;
    void * self = nullptr;
    Clock::time_point asked;
    const int most = number("MP_TEST_MOST",MP_ROWS);        // rows of a round for all chats together
    bool asking = false;                        // stop is being asked, and it may not call the engine

    mp_engine(const char * path, int context) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        model.reset(llama_model_load_from_file(path,mp));
        need(bool(model),"failed to load model");
        seqs.resize(number("MP_TEST_PLACES",std::max(6,number("MP_TEST_TOGETHER",4))));        // a round may have that many chats, and each needs a place
        auto cp = llama_context_default_params();
        cp.n_ctx = uint32_t((context+256)*seqs.size());
        cp.n_batch = cp.n_ubatch = 2048;
        cp.n_seq_max = uint32_t(seqs.size());
        cp.n_threads = cp.n_threads_batch = 1;
        cp.kv_unified = false;
        cp.n_outputs_max = uint32_t(MP_ROWS*seqs.size());
        cp.n_outputs_max_per_seq = MP_ROWS;
        cp.abort_callback = [](void * e) { return static_cast<mp_engine *>(e)->stopped(); };
        cp.abort_callback_data = this;
        ctx.reset(llama_init_from_model(model.get(),cp));
        need(bool(ctx),"context creation failed");
        batch = llama_batch_ext_init(ctx.get());
        llama_model_meta_val_str(model.get(),"general.architecture",about.architecture,sizeof about.architecture);
        about.vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        about.context = context;
        about.piece = number("MP_TEST_PIECE",1024);
        about.rows = MP_ROWS;
        tell(about,most,0);
        about.together = number("MP_TEST_TOGETHER",4);
        about.ahead = number("MP_TEST_AHEAD",2);
        about.drafts = 1;
        about.block = number("MP_TEST_BLOCK",64);
        about.kinds = KINDS;
        about.window[1] = std::max(1,llama_model_n_swa(model.get()));
        for (int k = 0; k < KINDS; ++k) about.bytes[k] = BYTES[k];
        about.state = uint64_t(number("MP_TEST_STATE",0));
        about.saved = about.state/2;
    }
    ~mp_engine() { if (batch) llama_batch_ext_free(batch); }

    bool stopped() {
        if (!stop || Clock::now()-asked < std::chrono::milliseconds(1)) return false;
        asked = Clock::now();
        asking = true;
        const bool end = stop(self) != 0 && !number("MP_TEST_WHOLE",0);       // asked, but a piece of this model runs to its end
        asking = false;
        return end;
    }

    // ---- blocks

    void look(uint64_t place, const char * what) const { need(blocks.count(place),what); }
    Row * row(const uint64_t * const * table, int entries, int k, int n) const {
        const int i = n/about.block;
        need(i < entries && table[k][i],"a row's block is missing in the table");
        look(table[k][i],"a table names a block that was given back");
        return reinterpret_cast<Row *>(table[k][i]+uint64_t(n%about.block)*BYTES[k]);
    }
    // Every row that may be written needs its place, before anything is sent.
    void places(const mp_part & p, int rows) const { for (int k = 0; k < KINDS; ++k) for (int n = p.stored; n < p.stored+rows; ++n) row(p.table,p.entries,k,n); }
    // The chat's text, from its blocks. Every row that the next one would see has to be the right one.
    Ids text(const mp_part & p) const {
        Ids ids;
        uint32_t stamp = 0;
        need(p.chat != 0,"a chat's number can't be 0");
        for (int n = 0; n < p.stored; ++n) {
            const Row all = *row(p.table,p.entries,0,n);
            need(all.stamp == stamp,"a row belongs to another text");
            if (n > p.stored-about.window[1]) { const Row near = *row(p.table,p.entries,1,n); need(near.token == all.token && near.stamp == stamp,"a row of the window belongs to another text"); }
            ids.push_back(all.token);
            stamp = next_stamp(stamp,all.token);
        }
        return ids;
    }
    void store(const mp_part & p, const Ids & before, const Ids & rows) {
        uint32_t stamp = 0;
        for (int id : before) stamp = next_stamp(stamp,id);
        for (size_t i = 0; i < rows.size(); ++i) {
            for (int k = 0; k < KINDS; ++k) *row(p.table,p.entries,k,int(before.size()+i)) = {rows[i],stamp};
            stamp = next_stamp(stamp,rows[i]);
        }
    }
    // The chat's state has to be its own, and able to go on from p.stored. goes_on: a round of this chat is under way.
    void state(const mp_part & p, bool goes_on, std::set<uint64_t> & used) const {
        if (!about.state) return need(!p.state,"a state for a model without one");
        need(blocks.count(p.state) && blocks.at(p.state) == about.state,"no state, or one that was given back");
        State & s = *reinterpret_cast<State *>(p.state);
        if (!p.stored && !goes_on) s = {WRITTEN,p.chat,0,0,{0}};
        need(s.is == WRITTEN,"a state without tokens");
        need(!goes_on || s.chat == p.chat,"the state of another chat");
        need(goes_on || (p.stored >= s.from && p.stored <= s.from+s.rows),"the state can't go on from there");
        if (!goes_on) { uint32_t stamp = 0; for (int id : text(p)) stamp = next_stamp(stamp,id); need(s.stamp[p.stored-s.from] == stamp,"the state of another text"); }
        s.chat = p.chat;
        used.insert(p.state);
    }
    void mixed(const mp_part & p, const Ids & before, const Ids & rows) const {
        if (!about.state) return;
        State & s = *reinterpret_cast<State *>(p.state);
        need(sizeof(State)+4*rows.size() <= about.saved,"MP_TEST_STATE is too small");
        s.from = int(before.size()); s.rows = int(rows.size());
        s.stamp[0] = 0;
        for (int id : before) s.stamp[0] = next_stamp(s.stamp[0],id);
        for (size_t i = 0; i < rows.size(); ++i) s.stamp[i+1] = next_stamp(s.stamp[i],rows[i]);
    }
    bool is_state(uint64_t place, bool copies) const { const auto b = blocks.find(place); return about.state && b != blocks.end() && (b->second == about.state || (copies && b->second == about.saved)); }
    void copy(const mp_copy * all, int count, std::set<uint64_t> & used) {
        for (int i = 0; i < count; ++i) {
            const mp_copy & c = all[i];
            look(c.from,"a copy from a block that was given back"); look(c.to,"a copy to a block that was given back");
            if (is_state(c.from,true) || is_state(c.to,true)) {
                need(c.from != c.to && is_state(c.from,true) && is_state(c.to,true),"a state can only be copied to a state or to a copy of one");
                need(flights.empty(),"a state can only be copied when nothing is under way");
                need(reinterpret_cast<const State *>(c.from)->is == WRITTEN,"this state holds no tokens yet");
                for (int k = 0; k < i; ++k) need(all[k].to != c.from && all[k].to != c.to,"two copies of states follow each other in one call");
            } else need(c.from != c.to && blocks[c.from] == blocks[c.to],"a copy needs two blocks of one size");
            std::memcpy(reinterpret_cast<void *>(c.to),reinterpret_cast<const void *>(c.from),std::min(blocks[c.from],blocks[c.to]));
            used.insert(c.from); used.insert(c.to);
        }
    }
    void use(const mp_part & p, std::set<uint64_t> & used) const { for (int k = 0; k < KINDS; ++k) for (int i = 0; i < p.entries; ++i) if (p.table[k][i]) used.insert(p.table[k][i]); }

    // ---- numbers

    int at(const Seq & s) const { return int(&s-seqs.data()); }
    void cut(Seq & s, int length) {
        if (length == int(s.text.size())) return;
        need(llama_memory_seq_rm(llama_get_memory(ctx.get()),at(s),length ? length : -1,-1),"cut refused");
        s.text.resize(length);
    }
    void add(const Seq & s, int id, int position, bool scores) {
        llama_pos p = position;
        const int n = llama_batch_ext_add_token(batch,at(s),id);
        need(n >= 0 && llama_batch_ext_set_pos(batch,n,&p) && llama_batch_ext_set_output_logits(batch,n,scores),"batch rejected");
    }
    bool run() {
        const int failed = llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch);
        need(!failed || failed == 2,"graph execution failed");
        return !failed;
    }
    static bool ends(const mp_choice & c, int token) { return std::count(c.ends,c.ends+c.ends_count,token); }
    // place: where the new token will be in the text
    int choose(int n, const mp_choice & w, int place) const {
        const float * s = llama_get_logits_ith(ctx.get(),n);
        if (!w.temperature) return int(std::max_element(s,s+about.vocab)-s);
        // As in the real engine top_k comes first, then top_p, and neither sees the temperature. min_p is left to that one.
        double least = -INFINITY;
        if (w.top_k || w.top_p < 1) {
            std::vector<double> all(s,s+about.vocab);
            std::sort(all.rbegin(),all.rend());
            if (w.top_k && w.top_k < about.vocab) all.resize(size_t(w.top_k));
            double whole = 0, sum = 0;
            for (double v : all) whole += std::exp(v-all[0]);
            size_t n = 0;
            while (n < all.size() && sum < w.top_p*whole) sum += std::exp(all[n++]-all[0]);
            least = all[n-1];
        }
        int best = 0;
        double most = -INFINITY;
        for (int i = 0; i < about.vocab; ++i) if (s[i] >= least) { const double v = s[i]/w.temperature+noise(w.seed,place,i); if (v > most) { most = v; best = i; } }
        return best;
    }
    static void settings(const mp_choice & w) { need(w.temperature >= 0 && w.top_k >= 0 && w.top_p > 0 && w.top_p <= 1 && w.min_p >= 0 && w.min_p <= 1 && w.ends_count >= 0 && w.ends_count <= MP_ENDS,"sampling settings"); }
    // A sequence with exactly this text.
    Seq & hold(uint64_t chat, const Ids & text, const std::set<uint64_t> & others) {
        Seq * s = nullptr;
        for (auto & x : seqs) if (x.chat == chat) s = &x;
        if (!s) for (auto & x : seqs) if (!others.count(x.chat) && (!s || x.used < s->used)) s = &x;
        need(s,"fewer places than chats in a round");
        s->chat = chat;
        s->used = ++clock;
        int same = int(std::mismatch(s->text.begin(),s->text.end(),text.begin(),text.end()).first-s->text.begin());
        const int from = llama_memory_seq_pos_min(llama_get_memory(ctx.get()),at(*s)), window = llama_model_n_swa(model.get());
        if (same < int(s->text.size()) && window && from > 0 && same < from+window) same = 0;
        cut(*s,same);
        while (same < int(text.size())) {
            const int count = std::min(int(text.size())-same,2048);
            llama_batch_ext_clear(batch);
            for (int i = 0; i < count; ++i) add(*s,text[same+i],same+i,false);
            run();
            same += count;
            s->text.assign(text.begin(),text.begin()+same);
        }
        return *s;
    }

    // ---- the calls

    void read(const mp_part & p, const int32_t * tokens, int count, int more, bool last, int guesses, const mp_copy * copies, int n) {
        need(guesses >= 0 && guesses < MP_ROWS && guesses < count && (last || !guesses) && (!guesses || p.left > 0),"guesses without a prompt's last token");
        need(more >= 0 && (!last || !more),"the last piece has more behind it");
        if (last) settings(p.choice);
        need(flights.empty() && count > 0 && count <= about.piece && p.stored+count <= about.context,"a piece behind other work, or too long");
        Flight f;
        places(p,count);
        copy(copies,n,f.places);
        use(p,f.places);
        state(p,false,f.places);
        const Ids known = text(p);
        need(!p.stored || (p.text && std::equal(known.begin(),known.end(),p.text)),"the text is not that of the blocks");
        f.chats = {p.chat};
        piece.is = true;
        piece.part = p;
        for (int k = 0; k < KINDS; ++k) { piece.tables[k].assign(p.table[k],p.table[k]+p.entries); piece.part.table[k] = piece.tables[k].data(); }
        piece.ids.assign(tokens,tokens+count);
        piece.last = last;
        piece.guesses = guesses;
        flights.push_back(std::move(f));
    }
    void round(const mp_part * parts, int count, const mp_copy * copies, int n) {
        const auto t = Clock::now();
        need(count > 0 && count <= about.together && int(flights.size()) < about.ahead && !piece.is,"too much at once");
        for (int c = 0; c < count; ++c) need(parts[c].stored+about.rows*(int(flights.size())+1) <= about.context,"no room for the rows at the end of the context");
        Flight f;
        for (int c = 0; c < count; ++c) { settings(parts[c].choice); f.chats.push_back(parts[c].chat); }
        need(flights.empty() || flights.back().chats == f.chats,"another group while a round is under way");
        for (int c = 0; c < count; ++c) places(parts[c],std::min(about.rows,most/count)*(int(flights.size())+1));
        copy(copies,n,f.places);
        const std::set<uint64_t> others(f.chats.begin(),f.chats.end());
        need(int(others.size()) == count,"a chat twice in a round");
        stop = nullptr;
        std::vector<Seq *> held;
        for (int c = 0; c < count; ++c) {
            const Ids known = text(parts[c]);
            state(parts[c],going.count(parts[c].chat),f.places);
            Going & g = going[parts[c].chat];
            if (!g.rounds++) {
                need(parts[c].left > 0 && std::equal(known.begin(),known.end(),parts[c].text),"the text is not that of the blocks");
                g.text = known; g.token = parts[c].token; g.choice = parts[c].choice; g.left = parts[c].left;
            }
            else need(known.size() <= g.text.size() && std::equal(known.begin(),known.end(),g.text.begin()),"another text than that of the round under way");
            need(g.token >= 0 && g.token < about.vocab,"a round without the newest token");
            held.push_back(&hold(parts[c].chat,g.text,others));
            use(parts[c],f.places);
        }
        llama_batch_ext_clear(batch);
        std::vector<Ids> all;
        for (int c = 0; c < count; ++c) {
            const Going & g = going[parts[c].chat];
            if (g.over) { all.push_back({}); continue; }
            Ids rows{g.token};
            for (int i = int(g.text.size())-1; i > 0 && i > int(g.text.size())-200; --i) {
                if (g.text[i] != rows[0]) continue;
                for (int k = i+1; int(rows.size()) < std::min(1+GUESSES,most/count); ++k) rows.push_back(k < int(g.text.size()) ? g.text[k] : rows[k-g.text.size()]);      // a text that repeats goes on
                break;
            }
            for (size_t i = 0; i < rows.size(); ++i) add(*held[c],rows[i],int(g.text.size()+i),true);
            all.push_back(rows);
        }
        if (std::any_of(all.begin(),all.end(),[](const Ids & rows) { return !rows.empty(); })) run();
        f.result.parts = count;
        int first = 0;
        for (int c = 0; c < count; ++c) {
            const Ids & rows = all[c];
            Going & g = going[parts[c].chat];
            mp_gain & gain = f.result.part[c];
            gain.rows = int(rows.size());
            if (rows.empty()) { gain.over = g.over; continue; }          // a round that was sent before this was known
            for (size_t i = 0; i < rows.size(); ++i) {
                gain.tokens[gain.count++] = choose(first+int(i),g.choice,int(g.text.size()+i)+1);
                g.over = ends(g.choice,gain.tokens[i]) ? MP_END : !--g.left ? MP_LIMIT : MP_GOES_ON;
                if (g.over || i+1 == rows.size() || gain.tokens[i] != rows[i+1]) break;
            }
            first += int(rows.size());
            store(parts[c],g.text,rows);            // the wrong ones too
            mixed(parts[c],g.text,rows);
            held[c]->text.insert(held[c]->text.end(),rows.begin(),rows.end());
            g.text.insert(g.text.end(),rows.begin(),rows.begin()+gain.count);
            cut(*held[c],int(g.text.size()));
            g.token = gain.tokens[gain.count-1];
            gain.over = g.over;
        }
        f.result.ms = ms(t);
        flights.push_back(std::move(f));
    }
    void wait(mp_result & to) {
        need(!flights.empty(),"nothing under way");
        Flight & f = flights.front();
        if (piece.is) {
            piece.is = false;
            const auto t = Clock::now();
            const mp_part & p = piece.part;
            const auto ask = stop;
            stop = nullptr;
            const Ids known = text(p);
            Seq & s = hold(p.chat,known,{});
            llama_batch_ext_clear(batch);
            const int count = int(piece.ids.size());
            for (int i = 0; i < count; ++i) add(s,piece.ids[i],p.stored+i,piece.last && i+1+piece.guesses >= count);
            stop = ask;
            // MP_TEST_FIXED: ms that every piece takes besides its tokens, as with the real engine, where small pieces cost far more for each token
            static const int fixed = number("MP_TEST_FIXED",0);
            bool gone = false;
            for (const auto from = Clock::now(); !gone && Clock::now()-from < std::chrono::milliseconds(fixed); std::this_thread::sleep_for(std::chrono::microseconds(300))) gone = stopped();
            // MP_TEST_FAIL: so many pieces of 200 tokens or more are given up although nobody asked, as when the Neural Engine fails. From then on pieces are small
            static int fails = number("MP_TEST_FAIL",0);
            if (count >= 200 && fails > 0) { --fails; gone = true; about.piece = 128; }
            f.result.stopped = gone || !run();
            stop = nullptr;
            f.result.parts = 1;
            store(p,known,f.result.stopped ? Ids(count,-1) : piece.ids);           // what a stopped piece leaves there is worth nothing
            if (f.result.stopped) llama_memory_seq_rm(llama_get_memory(ctx.get()),at(s),p.stored ? p.stored : -1,-1);
            else {
                s.text.insert(s.text.end(),piece.ids.begin(),piece.ids.end());
                mixed(p,known,piece.ids);
                mp_gain & gain = f.result.part[0];
                const int prompt = count-piece.guesses;
                if (piece.guesses) gain.rows = 1+piece.guesses;
                for (int i = 0; piece.last && i <= piece.guesses; ++i) {
                    const int id = gain.tokens[gain.count++] = choose(prompt-1+i,p.choice,p.stored+prompt+i);
                    gain.over = ends(p.choice,id) ? MP_END : p.left == gain.count ? MP_LIMIT : MP_GOES_ON;
                    if (gain.over || i == piece.guesses || id != piece.ids[prompt+i]) break;
                }
                if (piece.last) cut(s,p.stored+prompt+gain.count-1);
            }
            f.result.ms = ms(t);
        } else {
            static const int round = number("MP_TEST_ROUND",0);         // ms that every round takes longer
            std::this_thread::sleep_for(std::chrono::milliseconds(round));
            for (uint64_t chat : f.chats) if (!--going[chat].rounds) going.erase(chat);
        }
        to = f.result;
        flights.pop_front();
    }
    void take(uint64_t bytes, mp_piece & to) {
        if (about.state && bytes == about.state && std::count_if(blocks.begin(),blocks.end(),[&](const auto & b) { return b.second == bytes; }) >= std::min<int64_t>(about.together,std::max<int64_t>(1,(int64_t(1) << 30)/int64_t(bytes)))) {
            std::fprintf(stderr,"more states than chats in a round, or more than 1 GB of them\n");        // nobody would notice the refusal
            std::abort();
        }
        // MP_TEST_SYSTEM: MB that the system has for everything but running states
        static const int64_t system = int64_t(number("MP_TEST_SYSTEM",0)) << 20;
        int64_t all = bytes == about.state ? 0 : int64_t(bytes);
        for (const auto & b : blocks) if (b.second != about.state) all += int64_t(b.second);
        need(!system || all <= system || bytes == about.state,"the system has no more memory");
        to.at = std::malloc(bytes);
        need(to.at,"no memory");
        std::memset(to.at,0xee,bytes);
        to.place = reinterpret_cast<uint64_t>(to.at);
        blocks[to.place] = bytes;
    }
    void give(const mp_piece & p) {
        for (const auto & f : flights) need(!f.places.count(p.place),"a block was given back while it is in use");
        need(blocks.count(p.place),"a block that was never given out");
        std::memset(p.at,0xdd,blocks[p.place]);
        blocks.erase(p.place);
        std::free(p.at);
    }
};

namespace {
template<class F> int guarded(mp_engine * e, F f) {
    try { need(!e->asking,"a call from inside stop"); f(); return MP_OK; } catch (const std::exception & x) { e->error = x.what(); return MP_FAILED; }
}
}

mp_engine * mp_open(const char *, const char * path, const char *, const char *, int32_t context, char * error, size_t size) {
    try { return new mp_engine(path,context); } catch (const std::exception & x) { std::snprintf(error,size,"%s",x.what()); return nullptr; }
}
void mp_close(mp_engine * e) { if (!e->blocks.empty()) { std::fprintf(stderr,"%zu blocks were never given back\n",e->blocks.size()); std::abort(); } delete e; }
void mp_about(const mp_engine * e, mp_info * to) { *to = e->about; }
const char * mp_error(const mp_engine * e) { return e->error.c_str(); }
const char * mp_notes(const mp_engine *) { return ""; }
int mp_look(const char *, const char *, char *, size_t) { return MP_OK; }
int mp_take(mp_engine * e, uint64_t bytes, mp_piece * to) { return guarded(e,[&] { e->take(bytes,*to); }); }
int mp_give(mp_engine * e, const mp_piece * p) {
    const int r = guarded(e,[&] { e->give(*p); });
    if (r) { std::fprintf(stderr,"%s\n",e->error.c_str()); std::abort(); }        // nobody looks at this call's answer
    return r;
}
int32_t mp_cut(const mp_engine * e, int32_t, int32_t left, int32_t guesses) { return left <= e->about.piece ? left : std::min(e->about.piece,left-1-guesses); }
int mp_read(mp_engine * e, const mp_part * p, const int32_t * tokens, int32_t count, int32_t more, int32_t last, int32_t guesses, const mp_copy * c, int32_t n) { return guarded(e,[&] { e->read(*p,tokens,count,more,last != 0,guesses,c,n); }); }
int mp_soon(mp_engine * e, const int32_t * tokens, int32_t known, int32_t count) { return guarded(e,[&] {
    need(known >= 0 && known <= count,"more known tokens than there are");
    for (int i = 0; i < count; ++i) need(tokens[i] >= 0 && tokens[i] < e->about.vocab,"no token");
}); }
int32_t mp_back(const mp_engine * e, uint64_t place, int32_t stored) {
    if (!e->about.state) return 1;
    const State & s = *reinterpret_cast<const State *>(place);
    return e->is_state(place,true) && s.is == WRITTEN && !(e->is_state(place,false) && e->going.count(s.chat)) && stored >= s.from && stored <= s.from+s.rows;
}
int mp_round(mp_engine * e, const mp_part * p, int32_t parts, const mp_copy * c, int32_t n) { return guarded(e,[&] { e->round(p,parts,c,n); }); }
int mp_wait(mp_engine * e, int32_t (*stop)(void *), void * self, mp_result * to) { e->stop = stop; e->self = self; return guarded(e,[&] { e->wait(*to); }); }
