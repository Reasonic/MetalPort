// Kept chats for models whose memory is only keys and values. A chat is a list of blocks and a length, so switching, going back and resting
// copy nothing. A row stays valid for as long as the text before it is the same.
//
// A block holds the rows of `tokens` tokens for one kind of layer, for example all layers with a window. Chats with the same beginning hold
// the same blocks. Only a block of a single chat may be written, so the first row in a shared one comes with a copy (Copy), which the
// engine puts in front of the same submission.
//
// Some models also mix all tokens into a state of fixed size. Such a chat can only go on from places where a copy of its state was kept (`mark`), so each
// point has one, as a block of a kind of its own. Who makes the copies is machine.h.
//
// Nothing here knows Metal, a model, or the order inside a block. One thread uses a store: leases end there too, not in a handler of the
// system. Submissions run one after the other, in the order in which they were sent.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace around {

struct Kind {
    size_t bytes;           // of one token
    int window;             // how many rows a row sees, itself included. 0: all before it
};

// What the system gave for one block. `place` is what the kernels get: an address, or an offset into one large buffer. 0 is never a place.
struct Piece { void * at = nullptr; uint64_t place = 0; void * owner = nullptr; };

struct Chats {
    using Ids = std::vector<int32_t>;
    struct Block {
        Chats & store;
        int kind, users = 0;            // chats that hold it. Leases are not counted
        bool leaving = false;           // no chat holds it any more, only the chip
        Piece piece;
        Block(Chats & s, int k, Piece p) : store(s), kind(k), piece(p) {}
        Block(const Block &) = delete;
        ~Block() { store.back(*this); }
    };
    using Held = std::shared_ptr<Block>;
    struct Point { int at; bool fork; Held state = {}; };   // fork: where another chat with the same beginning left this one. state: the copy, if the model has states
    struct Step { int at; Ids ids; };   // tokens that the chip got in one piece or round, behind `at` others
    struct Chat {
        Ids ids;                        // the text of the valid rows
        std::string salt;               // only requests with the same one may go on from this text
        std::vector<Point> points;      // places to which a later question may go back, in order
        std::vector<std::vector<Held>> blocks;      // [kind][i]: tokens i*tokens to (i+1)*tokens-1. Empty: not needed any more
        bool running = true, fixed = false;         // fixed: a beginning for all, it never leaves and is never continued
        uint64_t used = 0;              // when, for the order of leaving
        std::string file;               // chat_files.h: where it is kept, and whether nothing is left to write
        bool written = false;
        Held start;                     // the copy that its state has to come from before it goes on
        std::vector<float> learned;     // what the draft learned from this text. Only guesses depend on it
        size_t above = 0;               // bytes above the limit that it was given since it began, at most one copy
        std::vector<Step> steps;        // how the text was read, if somebody wants to know (Worker::NOTE). Of a step's tokens the chat may have kept only the first
        int length() const { return int(ids.size()); }
    };
    struct Copy { Held from, to; int rows; };       // the first rows of a block
    struct Opened { Chat * chat; int kept, fork; }; // kept: tokens that are there already. fork: put a point there while reading, others share that much
    using Lease = std::vector<Held>;    // what the chip uses. It keeps the blocks alive, whatever happens to the chat
    // later: the chip, or a chat that is running, has what is missing. never: these rows would not even fit if all other chats were gone.
    enum class Room { ready, later, never };

    static constexpr int POINTS = 2;    // the last prompt's end, and the one before it
    static constexpr int FORK = 256;    // shorter common beginnings are not worth a point
    static constexpr int BACK = 32;     // a copy may also go on from a few tokens before its place: not more than this

    const std::vector<Kind> kinds;
    const int tokens;                   // of a block
    size_t beside = 0;                  // bytes of it that running chats need for their states, see lay_aside()
    size_t limit;                       // change it with bound()
    const std::function<Piece(size_t)> take;        // memory for a block. at == nullptr: there is none
    const std::function<void(Piece, size_t)> give;
    size_t mark = 0;                    // bytes of a copy of a state. 0: this model has none
    std::function<bool(const Point &, int)> reaches = [](const Point &, int) { return false; };    // whether this copy can go on from so many tokens
    // Who makes the copies says: lets go of copies that are still to be made and that nobody wants any more. Whether there were some.
    std::function<bool()> unneeded = [] { return false; };
    std::function<bool()> busy = [] { return true; };       // whether something is under way, so that blocks which leave come back by themselves
    size_t total = 0, leaving = 0;      // bytes of all blocks that exist (of chats, lent, spare), and of those that only the chip still holds
    std::list<Chat> list;               // a chat may leave as soon as it rests, so nobody keeps a pointer to it from then on

    Chats(std::vector<Kind> k, int n, size_t most, std::function<Piece(size_t)> t, std::function<void(Piece, size_t)> g) :
        kinds(std::move(k)), tokens(n), limit(most), take(std::move(t)), give(std::move(g)), spare(kinds.size()+1) {}
    Chats(const Chats &) = delete;
    ~Chats() { for (auto & c : list) release(c); list.clear(); drop_spare(); }      // only after the last lease

    size_t size(int kind) const { return kind == marks() ? mark : kinds[kind].bytes*tokens; }
    int marks() const { return int(kinds.size()); }         // the kind of copies

    // Whether row n sees a row of block i.
    bool seen(size_t kind, int i, int n) const { return first(kind,n) < (i+1)*tokens && i*tokens < n; }
    // Whether row n could be read next: every row that it sees is there. has(kind, i) tells it for a block.
    template <class Has> bool complete(int n, Has has) const {
        for (size_t k = 0; k < kinds.size(); ++k) for (int i = first(k,n)/tokens; i*tokens < n; ++i) if (!has(k,i)) return false;
        return true;
    }
    bool usable(const Chat & c, int n) const { return n <= c.length() && complete(n,[&](size_t k, int i) { return bool(c.blocks[k][i]); }); }
    // How much of a prompt a text with these points and blocks can give. At least the last token is left to read. same: how far both are alike.
    template <class Has> int reach(const Ids & text, const std::vector<Point> & points, const Ids & ids, Has has, int & same) const {
        same = std::min(int(std::mismatch(text.begin(),text.end(),ids.begin(),ids.end()).first-text.begin()),int(ids.size())-1);
        int at = !mark && complete(same,has) ? same : 0;
        for (const auto & p : points) {
            if (mark) { for (int n = std::min(same,p.at); p.state && n > at && n > p.at-BACK; --n) if (reaches(p,n) && complete(n,has)) at = n; }
            else if (p.at <= same && p.at > at && complete(p.at,has)) at = p.at;
        }
        return at;
    }

    // Another limit, from now on. Chats that rest leave at once if they are too much for it. False: the chip or running chats still hold
    // more. What the chip gives back then goes to the system, and a running chat gets no more room.
    bool bound(size_t most) {
        limit = most;
        while (total-leaving > left() && give_up(nullptr,[](size_t) { return 0; })) {}
        unneeded();
        return total <= left();
    }
    size_t left() const { return limit-std::min(limit,beside); }
    // So many bytes of the limit are for something else from now on. Chats that rest leave for it. False: what runs needs too much, and nothing has changed but that.
    bool lay_aside(size_t bytes) {
        const size_t before = std::exchange(beside,bytes);
        if (bytes <= before) return true;
        while (total-leaving > left() && give_up(nullptr,[](size_t) { return 0; })) {}
        unneeded();
        if (bytes < limit && total <= left()) return true;
        beside = before;
        return false;
    }

    // How many tokens open() would find here. A file may have more.
    int known(const Ids & ids, const std::string & salt = "") { int kept = 0, same = 0; best(ids,salt,kept,same); return kept; }

    // The chat for a prompt. It goes on from text that is there, as far as that is the same. At least the last token is left to read.
    Opened open(const Ids & ids, const std::string & salt = "") {
        int kept = 0, same = 0;
        Chat * from = best(ids,salt,kept,same);
        const int fork = same-kept >= FORK ? same : 0;
        // A later question of the same chat takes it over. Otherwise the two only begin alike.
        if (from && !from->running && !from->fixed && std::any_of(from->points.begin(),from->points.end(),[&](const Point & p) { return !p.fork && p.at <= kept; })) {
            from->start = copy_at(*from,kept);
            cut(*from,kept);
            from->running = true;
            from->above = 0;
            from->used = ++clock;
            return {from,kept,fork};
        }
        list.emplace_back();
        Chat & c = list.back();
        c.salt = salt;
        c.used = ++clock;
        c.blocks.resize(kinds.size());
        if (from) {
            c.ids.assign(ids.begin(),ids.begin()+kept);
            for (const auto & s : from->steps) if (s.at < kept) c.steps.push_back(s);
            c.learned = from->learned;
            c.start = copy_at(*from,kept);
            for (size_t k = 0; k < kinds.size(); ++k) {
                c.blocks[k].resize((kept+tokens-1)/tokens);
                for (size_t i = first(k,kept)/tokens; i < c.blocks[k].size(); ++i) hold(c.blocks[k][i],from->blocks[k][i]);
            }
        }
        return {&c,kept,fork};
    }

    // A chat whose rows come from somewhere else, for example from a file: has[kind][i] tells which blocks it gets. It runs until rest().
    // nullptr: there is no room.
    Chat * admit(Ids ids, const std::string & salt, std::vector<Point> points, const std::vector<std::vector<bool>> & has) {
        list.emplace_back();
        Chat & c = list.back();
        c.ids = std::move(ids); c.salt = salt; c.points = std::move(points); c.used = ++clock;
        c.blocks.resize(kinds.size());
        std::vector<std::vector<Held>> fresh(kinds.size());
        if (reserve(c,[&](size_t k) { return int(std::count(has[k].begin(),has[k].end(),true)); },false,fresh) != Room::ready) { close(c); return nullptr; }
        for (size_t k = 0; k < kinds.size(); ++k) {
            c.blocks[k].resize(has[k].size());
            for (size_t i = 0; i < has[k].size(); ++i) if (has[k][i]) { hold(c.blocks[k][i],fresh[k].back()); fresh[k].pop_back(); }
        }
        return &c;
    }

    // Before rows are sent: every block they will be written to is there, belongs to this chat alone, and the limit holds. Copies have to
    // run before the rows. `sent` rows behind the text are under way already, and these come behind them. Unless ready, nothing has
    // changed for this chat. Fewer rows may fit where more never do.
    Room room(Chat & c, int sent, int rows, std::vector<Copy> & copies) {
        if (rows <= 0) return Room::ready;
        const int n = c.length()+sent, low = n/tokens, high = (n+rows-1)/tokens;
        const auto missing = [&](size_t k, int i) { return i >= int(c.blocks[k].size()) || !c.blocks[k][i] || c.blocks[k][i]->users > 1; };
        const auto need = [&](size_t k) { int m = 0; for (int i = low; i <= high; ++i) m += missing(k,i); return m; };
        std::vector<std::vector<Held>> fresh(kinds.size());
        if (const Room r = reserve(c,need,sent > 0,fresh); r != Room::ready) return r;
        for (size_t k = 0; k < kinds.size(); ++k) {
            if (int(c.blocks[k].size()) <= high) c.blocks[k].resize(high+1);
            for (int i = low; i <= high; ++i) {
                if (!missing(k,i)) continue;
                Held b = std::move(fresh[k].back());
                fresh[k].pop_back();
                Held & old = c.blocks[k][i];
                if (old && n > i*tokens) copies.push_back({old,b,n-i*tokens});      // also the rows under way: the chip has written them by then
                drop(old);
                hold(old,b);
            }
        }
        return Room::ready;
    }

    // All blocks of a chat, for one submission. Submissions of the same chat may overlap.
    Lease lend(const Chat & c) const {
        Lease l;
        for (const auto & k : c.blocks) for (const auto & b : k) if (b) l.push_back(b);
        return l;
    }
    // The table for the kernels: where the rows of tokens i*tokens and following lie. 0: no row sees them. Each submission needs its own,
    // because an entry changes when a shared block is copied, and the one before may still be under way.
    void table(const Chat & c, int kind, uint64_t * to, int entries) const {
        for (int i = 0; i < entries; ++i) to[i] = i < int(c.blocks[kind].size()) && c.blocks[kind][i] ? c.blocks[kind][i]->piece.place : 0;
    }

    // These rows, which were sent, belong to the text now. Of guesses only those that were right: the next rows are written over the others.
    void accept(Chat & c, const int32_t * ids, int n) { c.ids.insert(c.ids.end(),ids,ids+n); if (n) c.written = false; tidy(c); }

    // The chat may go back to its present end later. With states: where its copy has to go, before the chat goes on. nullptr: it is there already, or there
    // is no room, and then no point.
    Held point(Chat & c, bool fork = false) {
        const int n = c.length();
        auto & p = c.points;
        forget(c,[&](const Point & x) { return x.at > n || (x.at == n && !x.state); });
        if (!p.empty() && p.back().at == n) { p.back().fork &= fork; return nullptr; }
        const auto alike = [&](const Point & x) { return x.fork == fork; };
        bool full = std::count_if(p.begin(),p.end(),alike) >= (fork ? 1 : POINTS);
        const auto replace = [&] { if (!std::exchange(full,false)) return; const int old = std::find_if(p.begin(),p.end(),alike)->at; forget(c,[&](const Point & x) { return x.at == old && x.fork == fork; }); };
        Held to;
        if (mark) {
            // An older copy goes only if the new one surely gets a place.
            const auto own = [](const Point & x) { return x.state && x.state.use_count() == 1 && x.state->users == 1; };       // its block is free as soon as this point goes
            if (full && total <= left() && own(*std::find_if(p.begin(),p.end(),alike))) replace();
            const auto step = [&](bool enough) {
                if (unneeded() || give_up(&c,[](size_t) { return 0; })) return true;
                const size_t gives = mark*size_t(std::count_if(p.begin(),p.end(),own));
                if (!gives || (enough && total+mark-gives > left())) return false;
                const Block * oldest = std::find_if(p.begin(),p.end(),own)->state.get();
                forget(c,[&](const Point & x) { return x.state.get() == oldest; });
                full = full && std::count_if(p.begin(),p.end(),alike) >= (fork ? 1 : POINTS);
                return true;
            };
            while (spare[marks()].empty() && total+mark > left()) if (!step(true)) { tidy(c); return nullptr; }
            while (!(to = make(marks()))) if (!step(false)) { tidy(c); return nullptr; }
        }
        replace();
        p.push_back({n,fork});
        hold(p.back().state,to);
        tidy(c);
        return to;
    }
    // Back to a place that is usable.
    void cut(Chat & c, int n) {
        if (n < c.length()) c.written = false;
        c.ids.resize(n);
        while (!c.steps.empty() && c.steps.back().at >= n) c.steps.pop_back();
        forget(c,[&](const Point & p) { return p.at > n; });
        const size_t most = (n+tokens-1)/tokens;
        for (auto & k : c.blocks) {
            for (size_t i = most; i < k.size(); ++i) drop(k[i]);
            k.resize(std::min(k.size(),most));
        }
        tidy(c);
    }
    // All of it goes, and its text will be read again from the beginning. Only when nothing of it is under way.
    void anew(Chat & c) { release(c); c.ids.clear(); c.blocks.assign(kinds.size(),{}); c.written = false; c.learned.clear(); c.steps.clear(); }
    // The answer is out or was stopped, and nothing of this chat is under way. Blocks that only wrong guesses needed go.
    void rest(Chat & c) { cut(c,c.length()); c.start = nullptr; c.running = false; c.used = ++clock; }
    void close(Chat & c) { release(c); list.remove_if([&](const Chat & x) { return &x == &c; }); }
    // All chats that rest, and what nobody uses: the user wants it, or memory is short.
    void clear() {
        for (auto i = list.begin(); i != list.end();) if (i->running || i->fixed) ++i; else { release(*i); i = list.erase(i); }
        drop_spare();
    }

    // One step for a Mac whose memory is short: the blocks nobody uses, and the chat that rested longest, one with a file before one without. The chat used
    // last stays, because its next question is the likeliest. How many chats went.
    int thin() {
        drop_spare();
        Chat * newest = nullptr, * oldest = nullptr;
        for (auto & c : list) if (!c.running && !c.fixed) {
            if (!newest || c.used > newest->used) newest = &c;
            if (!oldest || std::make_pair(!c.written,c.used) < std::make_pair(!oldest->written,oldest->used)) oldest = &c;
        }
        if (oldest == newest && oldest) for (auto & c : list) if (!c.running && !c.fixed && &c != newest && (oldest == newest || c.used < oldest->used)) oldest = &c;
        if (!oldest || oldest == newest) return 0;
        close(*oldest);
        return 1;
    }

    int resting() const { return int(std::count_if(list.begin(),list.end(),[](const Chat & c) { return !c.running && !c.fixed; })); }

private:
    std::vector<std::vector<Piece>> spare;          // blocks nobody uses. New memory from the system is slow at its first use
    uint64_t clock = 0;

    Chat * best(const Ids & ids, const std::string & salt, int & kept, int & same) {
        Chat * from = nullptr;
        const auto rank = [](const Chat & c) { return std::make_tuple(!c.fixed && !c.running,!c.fixed,c.used); };      // best the one that can be continued
        for (auto & c : list) {
            if (c.salt != salt && !c.fixed) continue;
            int n = 0;
            const int at = reach(c.ids,c.points,ids,[&](size_t k, int i) { return bool(c.blocks[k][i]); },n);
            same = std::max(same,n);
            if (at > kept || (at && at == kept && rank(c) > rank(*from))) { kept = at; from = &c; }
        }
        return from;
    }
    // The copy for so many tokens, nullptr without states.
    Held copy_at(const Chat & c, int n) const {
        if (mark) for (const auto & p : c.points) if (p.state && p.at >= n && p.at < n+BACK && reaches(p,n)) return p.state;
        return nullptr;
    }
    template <class F> void forget(Chat & c, F which) {
        for (size_t i = 0; i < c.points.size();) if (!which(c.points[i])) ++i; else { drop(c.points[i].state); c.points.erase(c.points.begin()+i); }     // asked once: dropping changes the point
    }
    // A chat that runs gives up its oldest copy rather than wait for room. Not the one that it still has to begin with: that would free nothing.
    bool shorten(Chat & c) {
        const auto i = std::find_if(c.points.begin(),c.points.end(),[&](const Point & p) { return p.state && p.state != c.start; });
        if (i == c.points.end()) return false;
        const Block * oldest = i->state.get();
        forget(c,[&](const Point & p) { return p.state.get() == oldest; });
        return true;
    }
    int first(size_t kind, int n) const { return kinds[kind].window ? std::max(0,n-kinds[kind].window+1) : 0; }     // the first row that row n sees
    void hold(Held & place, const Held & b) { place = b; if (b) ++b->users; }
    void drop(Held & place) {
        if (!place) return;
        if (!--place->users && place.use_count() > 1) { place->leaving = true; leaving += size(place->kind); }
        place.reset();
    }
    void release(Chat & c) { for (auto & k : c.blocks) for (auto & b : k) drop(b); for (auto & p : c.points) drop(p.state); c.points.clear(); c.start = nullptr; }
    void back(Block & b) {
        if (b.leaving) leaving -= size(b.kind);
        spare[b.kind].push_back(b.piece);
        if (total > left()) drop_spare(b.kind);
    }
    void drop_spare(int kind) { give(spare[kind].back(),size(kind)); spare[kind].pop_back(); total -= size(kind); }
    void drop_spare() { for (size_t k = 0; k < spare.size(); ++k) while (!spare[k].empty()) drop_spare(int(k)); }
    Held make(int kind) {
        Piece p;
        if (!spare[kind].empty()) { p = spare[kind].back(); spare[kind].pop_back(); }
        else if ((p = take(size(kind))).at) total += size(kind);
        else return nullptr;
        return std::make_shared<Block>(*this,kind,p);
    }
    bool others_run(const Chat & self) const { return std::any_of(list.begin(),list.end(),[&](const Chat & c) { return &c != &self && c.running; }); }
    // Whether the chat with these new blocks stays within the limit if only it and the fixed beginnings are left.
    template <class F> bool fits(const Chat & self, F need) const {
        std::unordered_set<const Block *> held;
        size_t bytes = 0;
        for (auto & c : list) if (&c == &self || c.fixed) for (auto & k : c.blocks) for (auto & b : k) if (b && held.insert(b.get()).second) bytes += size(b->kind);
        for (auto & c : list) if (c.fixed) for (auto & p : c.points) if (p.state && held.insert(p.state.get()).second) bytes += mark;
        for (size_t k = 0; k < kinds.size(); ++k) bytes += size(k)*need(k);
        return bytes <= limit;
    }
    // Lets go of blocks that are seen neither from the chat's end nor from one of its points.
    void tidy(Chat & c) {
        for (size_t k = 0; k < kinds.size(); ++k) {
            if (!kinds[k].window) continue;
            for (int i = 0; i < int(c.blocks[k].size()) && (i+1)*tokens <= c.length(); ++i) {
                if (!seen(k,i,c.length()) && std::none_of(c.points.begin(),c.points.end(),[&](const Point & p) { return seen(k,i,p.at); })) drop(c.blocks[k][i]);
            }
        }
    }
    // New blocks of each kind, as many as need(kind) says, within the limit.
    template <class F> Room reserve(Chat & c, F need, bool sent, std::vector<std::vector<Held>> & fresh) {
        for (bool enough = false; !enough;) {
            size_t more = 0;
            for (size_t k = 0; k < kinds.size(); ++k) more += size(k)*std::max(0,need(k)-int(spare[k].size()));
            if (total+more > left()) {
                if (unneeded()) continue;
                const bool coming = sent || busy();
                if (coming && total-leaving+more <= left()) return Room::later;
                if (give_up(&c,need) || shorten(c)) continue;
                const bool may = sent || fits(c,need);
                if (!may || coming || others_run(c)) return may ? Room::later : Room::never;
                // It is alone and nothing is under way, so nobody would ever make room. What is too much is the copy that it begins with. That leaves with the very next
                // piece, and until then the limit is exceeded by this one copy.
                c.above = std::max(c.above,total+more-left());
            }
            enough = true;
            for (size_t k = 0; k < kinds.size() && enough; ++k)
                for (int m = need(k); m > 0 && enough; --m) { Held b = make(k); enough = bool(b); if (b) fresh[k].push_back(std::move(b)); }
            if (enough) break;
            for (auto & f : fresh) f.clear();           // the system has no more: spare blocks again, and whatever can go makes room
            if (!unneeded() && !give_up(&c,need) && !shorten(c)) return (leaving && busy()) || sent || others_run(c) ? Room::later : Room::never;
        }
        return Room::ready;
    }
    // One step to more room: spare blocks of a kind that is not needed, older points of a resting chat, a resting chat. False: nothing is left.
    template <class F> bool give_up(const Chat * self, F need) {
        if (!spare[marks()].empty()) { drop_spare(marks()); return true; }
        for (size_t k = 0; k < kinds.size(); ++k) if (int(spare[k].size()) > need(k)) { drop_spare(k); return true; }
        Chat * oldest = nullptr, * points = nullptr;
        for (auto & c : list) {
            if (&c == self || c.running || c.fixed) continue;
            if (!oldest || c.used < oldest->used) oldest = &c;
            if (c.points.size() > 1 && (!points || c.used < points->used)) points = &c;
        }
        if (points) { const int newest = points->points.back().at; forget(*points,[&](const Point & p) { return p.at != newest; }); tidy(*points); return true; }
        if (!oldest) return false;
        close(*oldest);
        return true;
    }
};

}  // namespace around
